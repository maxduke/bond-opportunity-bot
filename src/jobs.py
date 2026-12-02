"""Scheduled daily briefing and smart-trigger alert job."""

from __future__ import annotations

import asyncio
import logging
from datetime import datetime
from typing import Any, Optional
from zoneinfo import ZoneInfo

from telegram.constants import ParseMode
from telegram.ext import ContextTypes

from .bond_data import (
    async_ensure_fund_fresh,
    async_ensure_macro_fresh,
    load_fund_meta_row,
    load_fund_nav,
    load_yield_wide,
)
from .config import ADMIN_USER_ID, DATA_CACHE_TTL_HOURS
from .database import (
    get_db,
    get_latest_snapshot,
    list_briefing_subscribers,
    list_user_rules,
    save_snapshot,
    update_rule_baseline,
    update_rule_observation,
)
from .formatters import format_daily_briefing
from .market import is_trading_day
from .presets import get_bond_preset, infer_bucket
from .scoring import (
    LEVEL_RANK,
    BondSnapshot,
    evaluate_latest_snapshot,
    extract_macro_overview,
    prepare_macro_features,
)

logger = logging.getLogger(__name__)
SHANGHAI_TZ = ZoneInfo("Asia/Shanghai")


def evaluate_smart_trigger(rule: dict[str, Any], snap: BondSnapshot) -> Optional[str]:
    """Determine whether a rule merits a smart-mode push notification."""
    if not bool(rule.get("is_pure_bond", 1)):
        # Secondary / equity-hybrid funds still warn on risk transitions, never pure-bond entry alerts
        base_risk = rule.get("alert_baseline_risk_flag")
        if base_risk is not None and bool(base_risk) != snap.risk_flag:
            return "风险状态变化"
        return None

    min_score = float(rule["min_score"])
    base_score = rule.get("alert_baseline_score")
    base_level = rule.get("alert_baseline_level")
    base_risk = rule.get("alert_baseline_risk_flag")

    reasons: list[str] = []
    if base_score is None:
        if snap.score >= min_score:
            reasons.append("首次达标")
    else:
        if float(base_score) < min_score <= snap.score:
            reasons.append("跨阈值达标")

    if base_level is not None:
        if LEVEL_RANK.get(snap.effective_level, 0) > LEVEL_RANK.get(str(base_level), 0) and snap.score >= min_score:
            reasons.append(f"等级升至 {snap.effective_level}")

    if base_risk is None:
        if snap.risk_flag:
            reasons.append("触发风险预警")
    else:
        if not bool(base_risk) and snap.risk_flag:
            reasons.append("进入风险预警")
        elif bool(base_risk) and not snap.risk_flag:
            reasons.append("风险预警解除")

    return "、".join(reasons) if reasons else None


async def daily_briefing_job(context: ContextTypes.DEFAULT_TYPE) -> None:
    """Run daily scheduled briefing across whitelisted subscribers with per-fund deduplication."""
    now = datetime.now(SHANGHAI_TZ)
    trading = is_trading_day(now.date())
    if trading is False:
        logger.info("非交易日 (%s)，跳过债基简报。", now.date())
        return
    if trading is None:
        logger.warning("无法确认 %s 是否为交易日，保守跳过简报。", now.date())
        if ADMIN_USER_ID is not None and context.bot_data.get("last_cal_alert") != now.date():
            context.bot_data["last_cal_alert"] = now.date()
            try:
                await context.bot.send_message(
                    chat_id=ADMIN_USER_ID,
                    text=f"⚠️ 交易日历暂无法确认 {now.date()} 是否开市，今日债基简报已保守跳过。",
                )
            except Exception as exc:
                logger.warning("通知管理员日历异常失败: %s", exc)
        return

    conn = get_db()
    subscribers = list_briefing_subscribers(conn=conn)
    if not subscribers:
        return

    try:
        await async_ensure_macro_fresh(conn, ttl_hours=DATA_CACHE_TTL_HOURS)
        wide = await asyncio.to_thread(load_yield_wide, conn)
        macro_df = prepare_macro_features(wide)
        overview = extract_macro_overview(macro_df)
    except Exception as exc:
        logger.exception("简报同步中债数据失败")
        if ADMIN_USER_ID is not None:
            try:
                await context.bot.send_message(
                    chat_id=ADMIN_USER_ID,
                    text=f"❌ 债基简报同步中债收益率失败: {exc}",
                )
            except Exception:
                pass
        return

    # Gather all active rules per subscriber and deduplicate fund_code refreshes
    user_rules: dict[int, list[dict[str, Any]]] = {}
    unique_codes: set[str] = set()
    for sub in subscribers:
        uid = int(sub["user_id"])
        rules = list_user_rules(uid, active_only=True, conn=conn)
        if rules:
            user_rules[uid] = rules
            for r in rules:
                unique_codes.add(str(r["fund_code"]))

    if not unique_codes:
        return

    # Refresh and cache raw fund data once per unique code
    fund_cache: dict[str, tuple[Optional[dict[str, Any]], Any, Optional[str]]] = {}
    for code in sorted(unique_codes):
        try:
            await async_ensure_fund_fresh(conn, code, ttl_hours=DATA_CACHE_TTL_HOURS)
            meta = await asyncio.to_thread(load_fund_meta_row, conn, code)
            nav_df = await asyncio.to_thread(load_fund_nav, conn, code)
            fund_cache[code] = (meta, nav_df, None)
        except Exception as exc:
            fund_cache[code] = (None, None, str(exc))

    for sub in subscribers:
        uid = int(sub["user_id"])
        mode = str(sub["briefing_mode"])
        rules = user_rules.get(uid)
        if not rules:
            continue

        evaluated_items: list[tuple[dict[str, Any], BondSnapshot, Optional[str]]] = []
        failed_items: list[tuple[dict[str, Any], str]] = []
        smart_triggered = False

        for rule in rules:
            code = str(rule["fund_code"])
            meta, nav_df, err = fund_cache.get(code, (None, None, "未知错误"))
            if err is not None or nav_df is None or nav_df.empty:
                failed_items.append((rule, err or "净值数据为空"))
                if mode == "smart":
                    smart_triggered = True
                continue

            try:
                preset = get_bond_preset(code)
                fund_name = (meta or {}).get("name") or rule.get("fund_name") or code
                stock_pct = (meta or {}).get("stock_pct")
                bucket = rule.get("bucket") or (
                    preset.bucket
                    if preset
                    else infer_bucket(
                        fund_name, (meta or {}).get("fund_type"), (meta or {}).get("benchmark_text")
                    )
                )
                prev_snap = get_latest_snapshot(rule["id"], conn=conn)
                snap = evaluate_latest_snapshot(
                    fund_code=code,
                    fund_name=fund_name,
                    bucket=bucket,
                    nav_df=nav_df,
                    macro_df=macro_df,
                    stock_pct=float(stock_pct) if stock_pct is not None else None,
                    prev_snapshot=prev_snap,
                )
                trigger_note = evaluate_smart_trigger(rule, snap)
                if trigger_note is not None:
                    smart_triggered = True

                update_rule_observation(
                    rule["id"],
                    snap.score,
                    snap.effective_level,
                    snap.risk_flag,
                    snap.nav_date,
                    snap.fund_name,
                    conn=conn,
                )
                save_snapshot(
                    rule["id"],
                    uid,
                    snap,
                    is_alert=(mode == "smart" and trigger_note is not None),
                    conn=conn,
                )
                evaluated_items.append((rule, snap, trigger_note))
            except Exception as exc:
                failed_items.append((rule, str(exc)))
                if mode == "smart":
                    smart_triggered = True

        should_send = (mode == "on") or (mode == "smart" and smart_triggered)
        if should_send:
            tag = (
                "🔔 <b>智能巡检触发通知</b>"
                if mode == "smart"
                else "📊 <b>每日债基机会与风控简报</b>"
            )
            msg_text = format_daily_briefing(overview, evaluated_items, failed_items, header_tag=tag)
            try:
                await context.bot.send_message(
                    chat_id=uid, text=msg_text, parse_mode=ParseMode.HTML
                )
                for rule, snap, _ in evaluated_items:
                    update_rule_baseline(
                        rule["id"], snap.score, snap.effective_level, snap.risk_flag, conn=conn
                    )
            except Exception as exc:
                logger.warning("发送简报给用户 %s 失败（保留旧告警基线）: %s", uid, exc)
        else:
            # Quiet smart check: keep baseline synchronized with current scheduled check
            for rule, snap, _ in evaluated_items:
                update_rule_baseline(
                    rule["id"], snap.score, snap.effective_level, snap.risk_flag, conn=conn
                )
