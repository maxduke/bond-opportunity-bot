"""Telegram command and callback handlers for Bond Opportunity Bot."""

from __future__ import annotations

import asyncio
import functools
import html
import logging
from typing import Any, Callable, Optional

from telegram import InlineKeyboardButton, InlineKeyboardMarkup, Update
from telegram.constants import ParseMode
from telegram.ext import ContextTypes

from .bond_data import (
    async_ensure_fund_fresh,
    async_ensure_macro_fresh,
    load_fund_meta_row,
    load_fund_nav,
    load_yield_wide,
)
from .config import ADMIN_USER_ID, BOND_ALERT_THRESHOLD, BRIEFING_TIMES_STR, DATA_CACHE_TTL_HOURS, INTRADAY_TIME
from .database import (
    add_whitelist,
    create_rule,
    delete_rule,
    get_briefing_mode,
    get_db,
    get_latest_snapshot,
    get_rule,
    get_rule_by_code,
    get_snapshot_by_id,
    is_whitelisted,
    list_user_rules,
    list_whitelist,
    remove_whitelist,
    save_snapshot,
    set_briefing_mode,
    set_rule_active,
    set_rule_threshold,
    update_rule_observation,
)
from .formatters import (
    format_check_summary,
    format_daily_briefing_chunks,
    format_macro_overview,
    format_rule_list_page,
    format_snapshot_detail,
)
from .market import expected_scoring_date
from .presets import (
    BUCKETS,
    DEFAULT_IMPORT_PRESETS,
    get_bond_preset,
    get_bucket_meta,
    infer_bucket,
)
from .scoring import (
    QUAL_PURE_BOND,
    BondSnapshot,
    evaluate_latest_snapshot,
    extract_macro_overview,
    prepare_macro_features,
)

logger = logging.getLogger(__name__)


def _require_whitelist(func: Callable[..., Any]) -> Callable[..., Any]:
    @functools.wraps(func)
    async def wrapper(update: Update, context: ContextTypes.DEFAULT_TYPE, *args, **kwargs):
        user = update.effective_user
        if user is None:
            return
        conn = get_db()
        if not is_whitelisted(user.id, conn=conn):
            if update.message:
                await update.message.reply_text("⛔ 你尚未加入白名单，请联系管理员授权。")
            elif update.callback_query:
                await update.callback_query.answer("⛔ 无权限", show_alert=True)
            return
        return await func(update, context, *args, **kwargs)

    return wrapper


def _require_admin(func: Callable[..., Any]) -> Callable[..., Any]:
    @functools.wraps(func)
    async def wrapper(update: Update, context: ContextTypes.DEFAULT_TYPE, *args, **kwargs):
        user = update.effective_user
        if user is None or ADMIN_USER_ID is None or user.id != ADMIN_USER_ID:
            if update.message:
                await update.message.reply_text("⛔ 该命令仅限管理员使用。")
            return
        return await func(update, context, *args, **kwargs)

    return wrapper


async def evaluate_fund_for_rule(
    fund_code: str,
    bucket: Optional[str] = None,
    prev_snapshot: Optional[dict[str, Any]] = None,
    force_refresh: bool = False,
    expected_date: Optional[str] = None,
    *,
    macro_df: Optional[Any] = None,
    overview: Optional[Any] = None,
) -> tuple[BondSnapshot, dict[str, Any], Any]:
    """Refresh macro/fund cache if needed and evaluate latest BondSnapshot."""
    conn = get_db()
    expected_date = expected_date or await expected_scoring_date()
    ttl = 0.0 if force_refresh else DATA_CACHE_TTL_HOURS
    if macro_df is None:
        await async_ensure_macro_fresh(
            conn, ttl_hours=ttl, force=force_refresh, required_date=expected_date
        )
        wide = await asyncio.to_thread(load_yield_wide, conn)
        macro_df = prepare_macro_features(wide)
    if overview is None:
        overview = extract_macro_overview(macro_df)
    await async_ensure_fund_fresh(
        conn, fund_code, ttl_hours=ttl, force=force_refresh, required_date=expected_date
    )

    meta = await asyncio.to_thread(load_fund_meta_row, conn, fund_code)
    nav_df = await asyncio.to_thread(load_fund_nav, conn, fund_code)

    preset = get_bond_preset(fund_code)
    fund_name = (meta or {}).get("name") or (preset.name if preset else fund_code)
    stock_pct = (meta or {}).get("stock_pct")
    if bucket is None:
        if preset is not None:
            bucket = preset.bucket
        else:
            bucket = infer_bucket(
                fund_name,
                (meta or {}).get("fund_type"),
                (meta or {}).get("benchmark_text"),
            )

    snap = evaluate_latest_snapshot(
        fund_code=fund_code,
        fund_name=fund_name,
        bucket=bucket,
        nav_df=nav_df,
        macro_df=macro_df,
        stock_pct=float(stock_pct) if stock_pct is not None else None,
        preset_is_pure=(preset.is_pure_bond if preset is not None else None),
        expected_date=expected_date,
        prev_snapshot=prev_snapshot,
        fund_type=(meta or {}).get("fund_type"),
    )
    is_pure = snap.qualification == QUAL_PURE_BOND
    return snap, {"is_pure_bond": is_pure, "meta": meta or {}}, overview


def _briefing_prompt_markup(user_id: int) -> Optional[InlineKeyboardMarkup]:
    conn = get_db()
    mode = get_briefing_mode(user_id, conn=conn)
    if mode != "off" or not BRIEFING_TIMES_STR.strip():
        return None
    return InlineKeyboardMarkup(
        [[InlineKeyboardButton("🔔 开启每日简报 (smart)", callback_data="briefing:smart")]]
    )


@_require_whitelist
async def start_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    await update.message.reply_text(
        "👋 欢迎使用 <b>场外债券基金机会监控 Bot (V2)</b>\n\n"
        "本系统基于 2019–2026 年中债曲线与复权净值实证模型：\n"
        "• 用中债利率分位 + Carry 利差 + AAA信用利差评估配置赔率（非追涨杀跌）\n"
        "• 内置「防接飞刀封顶」与「低噪音战术风险预警」\n\n"
        "快速开始:\n"
        "• <code>/addpresets</code> — 一键导入 9 只常用纯债基金预设\n"
        "• <code>/addbond 015736</code> — 添加指定基金监控\n"
        "• <code>/macro</code> — 查看中债收益率曲线与信用利差全景\n"
        "• <code>/briefing smart</code> — 仅在达标或风险预警时推送简报\n"
        "• 发送 <code>/help</code> 查看完整命令。",
        parse_mode=ParseMode.HTML,
    )


@_require_whitelist
async def help_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    user = update.effective_user
    admin_lines = ""
    if ADMIN_USER_ID is not None and user and user.id == ADMIN_USER_ID:
        admin_lines = (
            "\n\n<b>管理员命令</b>:\n"
            "• <code>/add_w &lt;user_id&gt;</code> — 添加白名单\n"
            "• <code>/del_w &lt;user_id&gt;</code> — 移除白名单\n"
            "• <code>/list_w</code> — 查看白名单与简报状态\n"
            "• <code>/refresh</code> — 强制刷新中债曲线与回购利率缓存"
        )
    await update.message.reply_text(
        "📖 <b>命令说明</b>\n\n"
        "• <code>/macro</code> — 中债国债收益率、FDR007 与 AAA信用利差全景\n"
        "• <code>/addbond &lt;代码&gt; [风格桶] [阈值]</code> — 添加监控（风格桶可选: "
        "<code>short_credit</code> / <code>rate_1_3y</code> / <code>mid_long_credit</code> / <code>rate_long</code>）\n"
        "• <code>/addpresets</code> — 一键导入 9 只已校准纯债预设\n"
        "• <code>/bondlist</code> — 浏览规则卡片并快捷查询/暂停/删除\n"
        "• <code>/bondcheck [id]</code> — 手动查询单个或全部启用规则评分\n"
        "• <code>/bondon &lt;id&gt;</code> / <code>/bondoff &lt;id&gt;</code> — 恢复 / 暂停规则\n"
        "• <code>/bondthreshold &lt;id&gt; &lt;分数&gt;</code> — 修改告警阈值（0–100）\n"
        "• <code>/delbond &lt;id&gt;</code> — 删除监控及历史快照\n"
        "• <code>/briefing on|smart|off</code> — 每日简报模式（默认时间: "
        f"<code>{BRIEFING_TIMES_STR or '未启用'}</code>，盘中复核 {INTRADAY_TIME or '关闭'}）"
        f"{admin_lines}",
        parse_mode=ParseMode.HTML,
    )


@_require_whitelist
async def macro_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    msg = await update.message.reply_text("⏳ 正在同步最新中债曲线与资金面数据...")
    conn = get_db()
    try:
        await async_ensure_macro_fresh(
            conn, ttl_hours=DATA_CACHE_TTL_HOURS, required_date=await expected_scoring_date()
        )
        wide = await asyncio.to_thread(load_yield_wide, conn)
        macro_df = prepare_macro_features(wide)
        overview = extract_macro_overview(macro_df)
        await msg.edit_text(format_macro_overview(overview), parse_mode=ParseMode.HTML)
    except Exception as exc:
        logger.exception("macro_command failed")
        await msg.edit_text(f"❌ 获取中债数据失败: {exc}")


@_require_whitelist
async def briefing_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    user_id = update.effective_user.id
    conn = get_db()
    if not context.args:
        mode = get_briefing_mode(user_id, conn=conn)
        await update.message.reply_text(
            f"📣 当前简报模式: <b>{mode}</b>（正式评分 <code>{BRIEFING_TIMES_STR or '全局未配置'}</code>，盘中复核 {INTRADAY_TIME or '关闭'}）\n"
            "用法: <code>/briefing on</code>（每日都推）| <code>/briefing smart</code>（盘中仅复核上期达标或新增风险，晚间推送达标或风险变化）| <code>/briefing off</code>",
            parse_mode=ParseMode.HTML,
        )
        return

    mode = context.args[0].strip().lower()
    if mode not in ("on", "smart", "off"):
        await update.message.reply_text(
            "❌ 模式只能是 <code>on</code>、<code>smart</code> 或 <code>off</code>。",
            parse_mode=ParseMode.HTML,
        )
        return
    set_briefing_mode(user_id, mode, conn=conn)
    desc = {
        "on": "已开启每日简报（每个交易日定时推送全部启用规则）。",
        "smart": "已开启智能静默巡检（盘中仅复核上期达标或新增风险，晚间推送新达标、升级、新增风险或异常）。",
        "off": "已关闭每日简报。",
    }[mode]
    await update.message.reply_text(f"✅ {desc}")


@_require_whitelist
async def add_bond_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not context.args:
        await update.message.reply_text(
            "用法: <code>/addbond &lt;基金代码&gt; [风格桶] [告警阈值]</code>\n"
            "示例: <code>/addbond 015736</code> 或 <code>/addbond 003376 rate_long 65</code>",
            parse_mode=ParseMode.HTML,
        )
        return

    code = context.args[0].strip()
    if not (code.isdigit() and len(code) == 6):
        await update.message.reply_text("❌ 请输入 6 位场外基金代码，例如 <code>015736</code>。", parse_mode=ParseMode.HTML)
        return

    bucket_arg: Optional[str] = None
    min_score = BOND_ALERT_THRESHOLD
    for arg in context.args[1:]:
        token = arg.strip()
        if token.lower() in BUCKETS:
            bucket_arg = token.lower()
        else:
            try:
                val = float(token)
            except ValueError:
                await update.message.reply_text(
                    f"❌ 无法识别参数 <code>{token}</code>。风格桶可选: {', '.join(BUCKETS)}",
                    parse_mode=ParseMode.HTML,
                )
                return
            if not (0.0 <= val <= 100.0):
                await update.message.reply_text("❌ 阈值必须在 0–100 之间。")
                return
            min_score = val

    user_id = update.effective_user.id
    conn = get_db()
    existing = get_rule_by_code(user_id, code, conn=conn)
    if existing is not None:
        await update.message.reply_text(
            f"ℹ️ 基金 <code>{code}</code> 已在你的监控列表中（规则 #{existing['id']}）。可使用 <code>/bondcheck {existing['id']}</code> 查询。",
            parse_mode=ParseMode.HTML,
        )
        return

    status_msg = await update.message.reply_text(f"⏳ 正在拉取并校验基金 <code>{code}</code> 净值与中债数据...", parse_mode=ParseMode.HTML)
    try:
        snap, info, _ = await evaluate_fund_for_rule(code, bucket=bucket_arg)
        rule = create_rule(
            user_id=user_id,
            fund_code=code,
            fund_name=snap.fund_name,
            bucket=snap.bucket,
            is_pure_bond=bool(info["is_pure_bond"]),
            min_score=min_score,
            score=snap.score,
            level=snap.effective_level,
            risk_flag=snap.risk_flag,
            nav_date=snap.nav_date,
            qualification=snap.qualification,
            initialize_baseline=not snap.is_stale,
            risk_reasons=snap.risk_reasons,
            conn=conn,
        )
        snap_id = save_snapshot(rule["id"], user_id, snap, is_alert=False, conn=conn)
        text, markup = format_check_summary(rule["id"], snap, snapshot_id=snap_id, min_score=min_score)
        extra_markup = _briefing_prompt_markup(user_id)
        if extra_markup is not None:
            rows = list(markup.inline_keyboard) + list(extra_markup.inline_keyboard)
            markup = InlineKeyboardMarkup(rows)
        await status_msg.edit_text(f"✅ 已添加监控规则\n\n{text}", parse_mode=ParseMode.HTML, reply_markup=markup)
    except Exception as exc:
        logger.warning("add_bond_command failed for %s: %s", code, exc)
        await status_msg.edit_text(f"❌ 添加失败: {exc}")


@_require_whitelist
async def add_presets_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    user_id = update.effective_user.id
    conn = get_db()
    status_msg = await update.message.reply_text(
        f"⏳ 正在同步中债曲线并批量导入 {len(DEFAULT_IMPORT_PRESETS)} 只纯债预设..."
    )
    added = []
    skipped = []
    failed = []

    try:
        expected_date = await expected_scoring_date()
        await async_ensure_macro_fresh(conn, ttl_hours=DATA_CACHE_TTL_HOURS, required_date=expected_date)
        wide = await asyncio.to_thread(load_yield_wide, conn)
        macro_df = prepare_macro_features(wide)
        overview = extract_macro_overview(macro_df)
    except Exception as exc:
        await status_msg.edit_text(f"❌ 同步中债曲线失败: {exc}")
        return

    for code in DEFAULT_IMPORT_PRESETS:
        if get_rule_by_code(user_id, code, conn=conn) is not None:
            skipped.append(code)
            continue
        try:
            snap, info, _ = await evaluate_fund_for_rule(
                code, expected_date=expected_date, macro_df=macro_df, overview=overview
            )
            rule = create_rule(
                user_id=user_id,
                fund_code=code,
                fund_name=snap.fund_name,
                bucket=snap.bucket,
                is_pure_bond=bool(info["is_pure_bond"]),
                min_score=BOND_ALERT_THRESHOLD,
                score=snap.score,
                level=snap.effective_level,
                risk_flag=snap.risk_flag,
                nav_date=snap.nav_date,
                qualification=snap.qualification,
                initialize_baseline=not snap.is_stale,
                risk_reasons=snap.risk_reasons,
                conn=conn,
            )
            save_snapshot(rule["id"], user_id, snap, is_alert=False, conn=conn)
            added.append(f"#{rule['id']} {snap.fund_name} ({snap.score:.1f} {snap.effective_level})")
        except Exception as exc:
            failed.append(f"{code}: {exc}")

    lines = [
        "📦 <b>预设批量导入完成</b>",
        f"• 新增: {len(added)} 只 | 已存在跳过: {len(skipped)} 只 | 失败: {len(failed)} 只",
    ]
    if added:
        lines.append("\n<b>已导入</b>:")
        lines.extend(f"  - {html.escape(item)}" for item in added)
    if failed:
        lines.append("\n<b>失败</b>:")
        lines.extend(f"  - {html.escape(item)}" for item in failed)

    markup = _briefing_prompt_markup(user_id)
    await status_msg.edit_text("\n".join(lines), parse_mode=ParseMode.HTML, reply_markup=markup)


@_require_whitelist
async def list_rules_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    user_id = update.effective_user.id
    conn = get_db()
    rules = list_user_rules(user_id, active_only=False, conn=conn)
    latest_map = {r["id"]: get_latest_snapshot(r["id"], conn=conn) for r in rules}
    text, markup = format_rule_list_page(rules, latest_map, page=0)
    await update.message.reply_text(text, parse_mode=ParseMode.HTML, reply_markup=markup)


@_require_whitelist
async def check_bond_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    user_id = update.effective_user.id
    conn = get_db()

    if context.args:
        try:
            rule_id = int(context.args[0])
        except ValueError:
            await update.message.reply_text("❌ 规则 ID 必须是整数。")
            return
        rule = get_rule(rule_id, conn=conn)
        if rule is None or rule["user_id"] != user_id:
            await update.message.reply_text("❌ 未找到该规则或无权查看。")
            return
        msg = await update.message.reply_text(f"⏳ 正在查询 #{rule_id} {rule.get('fund_name') or rule['fund_code']}...")
        try:
            prev_snap = get_latest_snapshot(rule_id, conn=conn)
            snap, _, _ = await evaluate_fund_for_rule(
                rule["fund_code"], bucket=rule["bucket"], prev_snapshot=prev_snap
            )
            update_rule_observation(
                rule_id,
                snap.score,
                snap.effective_level,
                snap.risk_flag,
                snap.nav_date,
                snap.fund_name,
                is_pure_bond=(snap.qualification == QUAL_PURE_BOND),
                conn=conn,
            )
            snap_id = save_snapshot(rule_id, user_id, snap, is_alert=False, conn=conn)
            text, markup = format_check_summary(rule_id, snap, snapshot_id=snap_id, min_score=float(rule["min_score"]))
            await msg.edit_text(text, parse_mode=ParseMode.HTML, reply_markup=markup)
        except Exception as exc:
            await msg.edit_text(f"❌ 查询失败: {exc}")
        return

    rules = list_user_rules(user_id, active_only=True, conn=conn)
    if not rules:
        await update.message.reply_text(
            "📭 当前没有启用的监控规则。请先 <code>/addbond</code> 或 <code>/addpresets</code>。",
            parse_mode=ParseMode.HTML,
        )
        return

    msg = await update.message.reply_text(f"⏳ 正在批量评估 {len(rules)} 只启用债基...")
    evaluated = []
    failed = []
    overview = None

    expected_date = await expected_scoring_date()
    try:
        await async_ensure_macro_fresh(
            conn, ttl_hours=DATA_CACHE_TTL_HOURS, required_date=expected_date
        )
        wide = await asyncio.to_thread(load_yield_wide, conn)
        macro_df = prepare_macro_features(wide)
        overview = extract_macro_overview(macro_df)
    except Exception as exc:
        await msg.edit_text(f"❌ 同步中债曲线失败: {exc}")
        return

    for rule in rules:
        try:
            prev_snap = get_latest_snapshot(rule["id"], conn=conn)
            snap, _, ov = await evaluate_fund_for_rule(
                rule["fund_code"],
                bucket=rule["bucket"],
                prev_snapshot=prev_snap,
                expected_date=expected_date,
                macro_df=macro_df,
                overview=overview,
            )
            if overview is None and ov is not None:
                overview = ov
            update_rule_observation(
                rule["id"],
                snap.score,
                snap.effective_level,
                snap.risk_flag,
                snap.nav_date,
                snap.fund_name,
                is_pure_bond=(snap.qualification == QUAL_PURE_BOND),
                conn=conn,
            )
            save_snapshot(rule["id"], user_id, snap, is_alert=False, conn=conn)
            evaluated.append((rule, snap, None))
        except Exception as exc:
            failed.append((rule, str(exc)))

    chunks = format_daily_briefing_chunks(
        overview, evaluated, failed, header_tag="🔎 <b>手动批量评分查询（不推进告警基线）</b>",
        opportunity_title="最新达标配置窗口",
    )
    await msg.edit_text(chunks[0], parse_mode=ParseMode.HTML)
    for extra in chunks[1:]:
        await update.message.reply_text(extra, parse_mode=ParseMode.HTML)


@_require_whitelist
async def toggle_rule_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    cmd = (update.message.text or "").split()[0].lstrip("/").split("@")[0].lower()
    enable = cmd == "bondon"
    if not context.args:
        await update.message.reply_text(f"用法: <code>/{cmd} &lt;规则ID&gt;</code>", parse_mode=ParseMode.HTML)
        return
    try:
        rule_id = int(context.args[0])
    except ValueError:
        await update.message.reply_text("❌ 规则 ID 必须是整数。")
        return

    user_id = update.effective_user.id
    conn = get_db()
    rule = get_rule(rule_id, conn=conn)
    if rule is None or rule["user_id"] != user_id:
        await update.message.reply_text("❌ 未找到该规则或无权操作。")
        return

    if not enable:
        set_rule_active(rule_id, False, conn=conn)
        await update.message.reply_text(f"⏸ 已暂停规则 #{rule_id} ({rule.get('fund_name') or rule['fund_code']})。")
        return

    msg = await update.message.reply_text(f"⏳ 正在恢复规则 #{rule_id} 并同步最新基线...")
    try:
        prev_snap = get_latest_snapshot(rule_id, conn=conn)
        snap, _, _ = await evaluate_fund_for_rule(rule["fund_code"], bucket=rule["bucket"], prev_snapshot=prev_snap)
        set_rule_active(
            rule_id,
            True,
            baseline_score=None if snap.is_stale else snap.score,
            baseline_level=snap.effective_level,
            baseline_risk_flag=snap.risk_flag,
            nav_date=snap.nav_date,
            baseline_qual=snap.qualification,
            baseline_risk_reasons=snap.risk_reasons,
            conn=conn,
        )
        update_rule_observation(
            rule_id,
            snap.score,
            snap.effective_level,
            snap.risk_flag,
            snap.nav_date,
            snap.fund_name,
            is_pure_bond=(snap.qualification == QUAL_PURE_BOND),
            conn=conn,
        )
        save_snapshot(rule_id, user_id, snap, is_alert=False, conn=conn)
        await msg.edit_text(
            f"▶️ 已恢复规则 #{rule_id}。"
            + ("数据待更新，保留告警基线。" if snap.is_stale else f"当前基线 <b>{snap.score:.1f}</b> {snap.effective_level}"),
            parse_mode=ParseMode.HTML,
        )
    except Exception as exc:
        await msg.edit_text(f"❌ 恢复失败: {exc}")


@_require_whitelist
async def threshold_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if len(context.args) < 2:
        await update.message.reply_text(
            "用法: <code>/bondthreshold &lt;规则ID&gt; &lt;分数&gt;</code>", parse_mode=ParseMode.HTML
        )
        return
    try:
        rule_id = int(context.args[0])
        score = float(context.args[1])
    except ValueError:
        await update.message.reply_text("❌ 参数格式错误。")
        return
    if not (0.0 <= score <= 100.0):
        await update.message.reply_text("❌ 阈值必须在 0–100 之间。")
        return

    conn = get_db()
    rule = get_rule(rule_id, conn=conn)
    if rule is None or rule["user_id"] != update.effective_user.id:
        await update.message.reply_text("❌ 未找到该规则或无权操作。")
        return

    set_rule_threshold(rule_id, score, conn=conn)
    fund_label = html.escape(str(rule.get("fund_name") or rule["fund_code"]))
    await update.message.reply_text(
        f"✅ 已将规则 #{rule_id} ({fund_label}) 的告警阈值修改为 <b>{score:.1f}</b>。",
        parse_mode=ParseMode.HTML,
    )


@_require_whitelist
async def delete_rule_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not context.args:
        await update.message.reply_text("用法: <code>/delbond &lt;规则ID&gt;</code>", parse_mode=ParseMode.HTML)
        return
    try:
        rule_id = int(context.args[0])
    except ValueError:
        await update.message.reply_text("❌ 规则 ID 必须是整数。")
        return

    conn = get_db()
    rule = get_rule(rule_id, conn=conn)
    if rule is None or rule["user_id"] != update.effective_user.id:
        await update.message.reply_text("❌ 未找到该规则或无权操作。")
        return

    markup = InlineKeyboardMarkup(
        [
            [
                InlineKeyboardButton("✅ 确认删除", callback_data=f"bond:delok:{rule_id}:0"),
                InlineKeyboardButton("❌ 取消", callback_data=f"bond:delno:{rule_id}:0"),
            ]
        ]
    )
    fund_label = html.escape(str(rule.get("fund_name") or rule["fund_code"]))
    await update.message.reply_text(
        f"⚠️ 确认删除规则 <b>#{rule_id} {fund_label}</b> 及其全部历史快照吗？",
        parse_mode=ParseMode.HTML,
        reply_markup=markup,
    )


@_require_whitelist
async def bond_callback(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    query = update.callback_query
    if query is None:
        return
    await query.answer()

    user_id = update.effective_user.id
    conn = get_db()
    data = query.data or ""

    if data == "briefing:smart":
        set_briefing_mode(user_id, "smart", conn=conn)
        await query.edit_message_reply_markup(reply_markup=None)
        await query.message.reply_text(
            "✅ 已为你开启智能静默巡检简报 (<code>/briefing smart</code>)。",
            parse_mode=ParseMode.HTML,
        )
        return

    parts = data.split(":")
    if len(parts) < 3 or parts[0] != "bond":
        return

    action = parts[1]

    if action == "page":
        page = int(parts[2])
        rules = list_user_rules(user_id, active_only=False, conn=conn)
        latest_map = {r["id"]: get_latest_snapshot(r["id"], conn=conn) for r in rules}
        text, markup = format_rule_list_page(rules, latest_map, page=page)
        await query.edit_message_text(text, parse_mode=ParseMode.HTML, reply_markup=markup)
        return

    if action == "detail":
        snap_id = int(parts[2])
        snap_row = get_snapshot_by_id(snap_id, conn=conn)
        if snap_row is None or snap_row["user_id"] != user_id:
            await query.message.reply_text("ℹ️ 该快照已不存在或无权查看。")
            return
        await query.message.reply_text(format_snapshot_detail(snap_row), parse_mode=ParseMode.HTML)
        return

    rule_id = int(parts[2])
    rule = get_rule(rule_id, conn=conn)
    if rule is None or rule["user_id"] != user_id:
        await query.message.reply_text("ℹ️ 该规则已删除或无权操作。")
        return

    page = int(parts[3]) if len(parts) >= 4 else 0

    if action == "check":
        try:
            prev_snap = get_latest_snapshot(rule_id, conn=conn)
            snap, _, _ = await evaluate_fund_for_rule(
                rule["fund_code"], bucket=rule["bucket"], prev_snapshot=prev_snap
            )
            update_rule_observation(
                rule_id,
                snap.score,
                snap.effective_level,
                snap.risk_flag,
                snap.nav_date,
                snap.fund_name,
                is_pure_bond=(snap.qualification == QUAL_PURE_BOND),
                conn=conn,
            )
            snap_id = save_snapshot(rule_id, user_id, snap, is_alert=False, conn=conn)
            text, markup = format_check_summary(rule_id, snap, snapshot_id=snap_id, min_score=float(rule["min_score"]))
            await query.message.reply_text(text, parse_mode=ParseMode.HTML, reply_markup=markup)
        except Exception as exc:
            await query.message.reply_text(f"❌ 查询 #{rule_id} 失败: {exc}")
        return

    if action == "toggle":
        if rule["is_active"]:
            set_rule_active(rule_id, False, conn=conn)
        else:
            try:
                prev_snap = get_latest_snapshot(rule_id, conn=conn)
                snap, _, _ = await evaluate_fund_for_rule(
                    rule["fund_code"], bucket=rule["bucket"], prev_snapshot=prev_snap
                )
                set_rule_active(
                    rule_id,
                    True,
                    baseline_score=None if snap.is_stale else snap.score,
                    baseline_level=snap.effective_level,
                    baseline_risk_flag=snap.risk_flag,
                    nav_date=snap.nav_date,
                    baseline_qual=snap.qualification,
                    baseline_risk_reasons=snap.risk_reasons,
                    conn=conn,
                )
                update_rule_observation(
                    rule_id,
                    snap.score,
                    snap.effective_level,
                    snap.risk_flag,
                    snap.nav_date,
                    snap.fund_name,
                    is_pure_bond=(snap.qualification == QUAL_PURE_BOND),
                    conn=conn,
                )
                save_snapshot(rule_id, user_id, snap, is_alert=False, conn=conn)
            except Exception as exc:
                await query.message.reply_text(f"❌ 恢复规则 #{rule_id} 失败: {exc}")
                return
        rules = list_user_rules(user_id, active_only=False, conn=conn)
        latest_map = {r["id"]: get_latest_snapshot(r["id"], conn=conn) for r in rules}
        text, markup = format_rule_list_page(rules, latest_map, page=page)
        await query.edit_message_text(text, parse_mode=ParseMode.HTML, reply_markup=markup)
        return

    if action == "delask":
        markup = InlineKeyboardMarkup(
            [
                [
                    InlineKeyboardButton("✅ 确认删除", callback_data=f"bond:delok:{rule_id}:{page}"),
                    InlineKeyboardButton("❌ 取消", callback_data=f"bond:delno:{rule_id}:{page}"),
                ]
            ]
        )
        fund_label = html.escape(str(rule.get("fund_name") or rule["fund_code"]))
        await query.edit_message_text(
            f"⚠️ 确认删除规则 <b>#{rule_id} {fund_label}</b>？",
            parse_mode=ParseMode.HTML,
            reply_markup=markup,
        )
        return

    if action == "delok":
        delete_rule(rule_id, conn=conn)
        rules = list_user_rules(user_id, active_only=False, conn=conn)
        latest_map = {r["id"]: get_latest_snapshot(r["id"], conn=conn) for r in rules}
        text, markup = format_rule_list_page(rules, latest_map, page=page)
        await query.edit_message_text(f"🗑 已删除规则 #{rule_id}\n\n{text}", parse_mode=ParseMode.HTML, reply_markup=markup)
        return

    if action == "delno":
        rules = list_user_rules(user_id, active_only=False, conn=conn)
        latest_map = {r["id"]: get_latest_snapshot(r["id"], conn=conn) for r in rules}
        text, markup = format_rule_list_page(rules, latest_map, page=page)
        await query.edit_message_text(text, parse_mode=ParseMode.HTML, reply_markup=markup)


# --- Admin commands ---


@_require_admin
async def add_whitelist_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not context.args:
        await update.message.reply_text("用法: /add_w <user_id>")
        return
    try:
        uid = int(context.args[0])
    except ValueError:
        await update.message.reply_text("❌ user_id 必须是整数。")
        return
    added = add_whitelist(uid, conn=get_db())
    await update.message.reply_text(f"✅ 用户 {uid} 已加入白名单。" if added else f"ℹ️ 用户 {uid} 已在白名单中。")


@_require_admin
async def del_whitelist_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not context.args:
        await update.message.reply_text("用法: /del_w <user_id>")
        return
    try:
        uid = int(context.args[0])
    except ValueError:
        await update.message.reply_text("❌ user_id 必须是整数。")
        return
    if uid == ADMIN_USER_ID:
        await update.message.reply_text("❌ 不能移除管理员自己。")
        return
    removed = remove_whitelist(uid, conn=get_db())
    await update.message.reply_text(f"✅ 已移除用户 {uid}。" if removed else f"ℹ️ 用户 {uid} 不在白名单中。")


@_require_admin
async def list_whitelist_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    rows = list_whitelist(conn=get_db())
    lines = ["👥 <b>白名单列表</b>"]
    for r in rows:
        lines.append(f"• <code>{r['user_id']}</code> | 简报: <b>{r['briefing_mode']}</b>")
    await update.message.reply_text("\n".join(lines), parse_mode=ParseMode.HTML)


@_require_admin
async def refresh_cache_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    msg = await update.message.reply_text("⏳ 正在强制刷新中债收益率曲线与回购利率缓存...")
    conn = get_db()
    try:
        info = await async_ensure_macro_fresh(conn, ttl_hours=0.0, force=True)
        await msg.edit_text(
            f"{'✅ 宏观缓存已刷新' if info['refreshed'] else '⚠️ 本次未完成宏观刷新'}。"
            f"中债共 {info['n_days']} 个交易日，完整曲线至 {info['max_date'] or '暂无'}，"
            f"FDR007 至 {info['repo_max_date'] or '暂无'}。"
        )
    except Exception as exc:
        await msg.edit_text(f"❌ 刷新失败: {exc}")
