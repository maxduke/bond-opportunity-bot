"""HTML message formatters and inline keyboards for Bond Opportunity Bot."""

from __future__ import annotations

import html
import json
from typing import Any, Optional

from telegram import InlineKeyboardButton, InlineKeyboardMarkup

from .config import OPPORTUNITY_LEVEL_ACTIONS, OPPORTUNITY_LEVEL_LABELS
from .presets import get_bucket_meta
from .scoring import (
    QUAL_EQUITY_HYBRID,
    QUAL_PURE_BOND,
    QUAL_UNVERIFIED,
    BondSnapshot,
    MacroOverview,
    is_opportunity_eligible,
    level_emoji,
)

PAGE_SIZE = 4
MAX_TELEGRAM_CHARS = 3800


def _esc(val: Any) -> str:
    return html.escape(str(val if val is not None else ""))


def _fmt_num(val: Optional[float], fmt: str = ".2f", suffix: str = "") -> str:
    if val is None:
        return "-"
    return f"{val:{fmt}}{suffix}"


def _fmt_pct01(val: Optional[float]) -> str:
    if val is None:
        return "-"
    return f"{val * 100.0:.0f}%"


def _fmt_delta(delta: Optional[float], fmt: str = "+.1f") -> str:
    if delta is None:
        return ""
    return f" ({delta:{fmt}})"


def format_level_badge(level: str, knife_capped: bool = False) -> str:
    emoji = level_emoji(level)
    label = OPPORTUNITY_LEVEL_LABELS.get(level, level)
    suffix = " [防接飞刀封顶]" if knife_capped else ""
    return f"{emoji} <b>{level} ({_esc(label)})</b>{suffix}"


def format_macro_overview(overview: Optional[MacroOverview]) -> str:
    """Format latest ChinaBond curve, repo funding, and credit spread overview."""
    if overview is None:
        return "⚠️ 暂无中债收益率曲线数据，请稍后重试或执行 /refresh。"

    repo_lag = (
        f" [缓存 {_esc(overview.repo_date)}]"
        if overview.repo_date and overview.repo_date < overview.date
        else ""
    )
    lines = [
        f"🏦 <b>中债利率与利差全景</b> ({_esc(overview.date)})",
        f"• 1Y 国债: <code>{_fmt_num(overview.tsy_y1, '.2f', '%')}</code> (3Y分位 {_fmt_pct01(overview.tsy_y1_pct3y)})",
        f"• 3Y 国债: <code>{_fmt_num(overview.tsy_y3, '.2f', '%')}</code> (3Y分位 {_fmt_pct01(overview.tsy_y3_pct3y)})",
        f"• 5Y 国债: <code>{_fmt_num(overview.tsy_y5, '.2f', '%')}</code> (3Y分位 {_fmt_pct01(overview.tsy_y5_pct3y)})",
        f"• 10Y 国债: <code>{_fmt_num(overview.tsy_y10, '.2f', '%')}</code> (3Y分位 {_fmt_pct01(overview.tsy_y10_pct3y)})",
        f"• 30Y 国债: <code>{_fmt_num(overview.tsy_y30, '.2f', '%')}</code>",
        f"• 资金面 FDR007: <code>{_fmt_num(overview.fdr007, '.2f', '%')}</code> (20日均 {_fmt_num(overview.fdr007_ma20, '.2f', '%')}){repo_lag}",
        f"• AAA 3Y信用利差: <code>{_fmt_num(overview.credit_3y_bps, '.0f', ' bps')}</code> (3Y分位 {_fmt_pct01(overview.credit_3y_pct3y)})",
        f"• AAA 5Y信用利差: <code>{_fmt_num(overview.credit_5y_bps, '.0f', ' bps')}</code> (3Y分位 {_fmt_pct01(overview.credit_5y_pct3y)})",
    ]
    return "\n".join(lines)


def format_check_summary(
    rule_id: int,
    snap: BondSnapshot,
    snapshot_id: Optional[int] = None,
    min_score: Optional[float] = None,
) -> tuple[str, InlineKeyboardMarkup]:
    """Render concise summary card with inline detail and re-check buttons."""
    action = OPPORTUNITY_LEVEL_ACTIONS.get(snap.effective_level, "")
    delta_str = _fmt_delta(snap.score_delta)
    thresh_str = f" | 阈值 {min_score:.0f}" if min_score is not None else ""

    lines = [
        f"📄 <b>#{rule_id} {_esc(snap.fund_name)}</b> (<code>{_esc(snap.fund_code)}</code>)",
        f"风格桶: {_esc(snap.bucket_label)} | 锚定 {_esc(snap.tenor_label)} (<code>{_fmt_num(snap.bench_yield, '.2f', '%')}</code>)",
        f"V2 评分: <b>{snap.score:.1f}/100</b>{delta_str} | {format_level_badge(snap.effective_level, snap.knife_capped)}{thresh_str}",
    ]
    if action and not snap.is_stale and snap.qualification == QUAL_PURE_BOND:
        lines.append(f"配置建议: {_esc(action)}")

    if snap.is_stale:
        lines.append(f"⏳ <b>数据待更新</b>: {_esc('；'.join(snap.stale_reasons))}")
    if snap.knife_capped:
        lines.append(
            f"🛡 <b>防接飞刀保护</b>: 原始等级 {snap.raw_level} 已封顶为 MODERATE"
            f"（20日利率变化 {_fmt_num(snap.yield_chg20_bps, '+.0f', 'bps')}，5日净值 {_fmt_num(snap.nav_ret5_bps, '+.0f', 'bps')}）"
        )
    if snap.risk_flag:
        lines.append(f"🚨 <b>战术风险预警</b>: {_esc('、'.join(snap.risk_reasons))}")
    if snap.equity_warning:
        lines.append(f"⚠️ {_esc(snap.equity_warning)}")

    lines.append(
        f"分项: 利率估值 <b>{snap.yield_3y_score + snap.yield_1y_score:.1f}</b>/40 | "
        f"安全垫 <b>{snap.carry_score + snap.credit_spread_score:.1f}</b>/35 | "
        f"均值回归 <b>{snap.yield_ma60_score:.1f}</b>/15 | "
        f"企稳 <b>{snap.stabilization_score:.1f}</b>/10"
    )
    lines.append(
        f"关键指标: Carry <code>{_fmt_num(snap.carry_bps, '+.0f', 'bps')}</code> | "
        f"AAA信用利差 <code>{_fmt_num(snap.credit_3y_bps, '.0f', 'bps')}</code> | "
        f"5日净值 <code>{_fmt_num(snap.nav_ret5_bps, '+.0f', 'bps')}</code>"
    )
    lines.append(f"数据日期: 净值 <code>{_esc(snap.nav_date)}</code> | 中债 <code>{_esc(snap.macro_date)}</code>")

    buttons = []
    if snapshot_id is not None:
        buttons.append(InlineKeyboardButton("📊 完整明细", callback_data=f"bond:detail:{snapshot_id}"))
    buttons.append(InlineKeyboardButton("🔄 重新查询", callback_data=f"bond:check:{rule_id}"))
    return "\n".join(lines), InlineKeyboardMarkup([buttons])


def format_snapshot_detail(snapshot_row: dict[str, Any]) -> str:
    """Render full factor breakdown from a persisted snapshot row without network calls."""
    raw_json = snapshot_row.get("breakdown_json") or "{}"
    data = json.loads(raw_json) if isinstance(raw_json, str) else dict(raw_json)
    deltas = data.get("factor_deltas") or {}

    def _d(key: str) -> str:
        val = deltas.get(key)
        return _fmt_delta(float(val)) if val is not None else ""

    score = float(data.get("score", snapshot_row.get("score", 0.0)))
    eff_level = str(data.get("effective_level", snapshot_row.get("effective_level", "NEUTRAL")))
    raw_level = str(data.get("raw_level", snapshot_row.get("raw_level", eff_level)))
    knife_capped = bool(data.get("knife_capped", snapshot_row.get("knife_capped", False)))
    risk_reasons = data.get("risk_reasons") or []
    if isinstance(risk_reasons, str):
        risk_reasons = [x for x in risk_reasons.split(",") if x]

    y3_s = float(data.get("yield_3y_score", 0.0))
    y1_s = float(data.get("yield_1y_score", 0.0))
    carry_s = float(data.get("carry_score", 0.0))
    cs_s = float(data.get("credit_spread_score", 0.0))
    ma60_s = float(data.get("yield_ma60_score", 0.0))
    stab_s = float(data.get("stabilization_score", 0.0))

    lines = [
        f"🔎 <b>完整评分明细 — {_esc(data.get('fund_name', data.get('fund_code')))}</b> (<code>{_esc(data.get('fund_code'))}</code>)",
        f"风格桶: {_esc(data.get('bucket_label', ''))} | 锚定 {_esc(data.get('tenor_label', ''))}",
        f"总分: <b>{score:.1f}/100</b>{_fmt_delta(data.get('score_delta'))} | {format_level_badge(eff_level, knife_capped)}",
    ]
    if knife_capped:
        lines.append(f"• 原始等级: {raw_level}（因利率急升或净值连跌触发防接飞刀封顶）")
    if risk_reasons:
        lines.append(f"• 🚨 战术风险预警: {_esc('、'.join(risk_reasons))}")
    if data.get("equity_warning"):
        lines.append(f"• ⚠️ {_esc(data['equity_warning'])}")

    lines.extend(
        [
            "",
            "<b>一、利率估值 (40 分)</b>",
            f"• 3Y 国债分位: <b>{y3_s:.1f}</b>/25{_d('yield_3y_score')} （当前 {_fmt_num(data.get('bench_yield'), '.2f', '%')}，3Y分位 {_fmt_pct01(data.get('yield_3y_pct'))}）",
            f"• 1Y 国债分位: <b>{y1_s:.1f}</b>/15{_d('yield_1y_score')} （1Y分位 {_fmt_pct01(data.get('yield_1y_pct'))}）",
            "",
            "<b>二、票息与信用安全垫 (35 分)</b>",
            f"• Carry 利差: <b>{carry_s:.1f}</b>/20{_d('carry_score')} （基准 - FDR007_MA20 = {_fmt_num(data.get('carry_bps'), '+.0f', ' bps')}，MA20={_fmt_num(data.get('fdr007_ma20'), '.2f', '%')}）",
            f"• AAA 信用利差: <b>{cs_s:.1f}</b>/15{_d('credit_spread_score')} （MTN_AAA_3Y - 国债3Y = {_fmt_num(data.get('credit_3y_bps'), '.0f', ' bps')}）",
            "",
            "<b>三、利率均值回归 (15 分)</b>",
            f"• 偏离 MA60: <b>{ma60_s:.1f}</b>/15{_d('yield_ma60_score')} （Yield - MA60 = {_fmt_num(data.get('yield_vs_ma60_bps'), '+.1f', ' bps')}）",
            "",
            "<b>四、企稳防接飞刀 (10 分)</b>",
            f"• 5日复权净值企稳: <b>{stab_s:.1f}</b>/10{_d('stabilization_score')} （5日回报 {_fmt_num(data.get('nav_ret5_bps'), '+.0f', ' bps')}，RSI14={_fmt_num(data.get('nav_rsi14'), '.1f')}）",
            "",
            f"单位净值: <code>{_fmt_num(data.get('unit_nav'), '.4f')}</code> | 复权累计因子: <code>{_fmt_num(data.get('reinv_nav'), '.4f')}</code>",
            f"净值日期: <code>{_esc(data.get('nav_date'))}</code> | 中债日期: <code>{_esc(data.get('macro_date'))}</code>",
        ]
    )
    return "\n".join(lines)


def format_rule_list_page(
    rules: list[dict[str, Any]],
    latest_snapshots: dict[int, Optional[dict[str, Any]]],
    page: int = 0,
    page_size: int = PAGE_SIZE,
) -> tuple[str, InlineKeyboardMarkup]:
    """Render paginated rule cards with per-rule action buttons."""
    if not rules:
        return (
            "📭 你还没有添加债券基金监控。\n"
            "• 单个添加: <code>/addbond 015736</code>\n"
            "• 一键导入9只纯债预设: <code>/addpresets</code>",
            InlineKeyboardMarkup([]),
        )

    total_pages = max(1, (len(rules) + page_size - 1) // page_size)
    page = max(0, min(page, total_pages - 1))
    chunk = rules[page * page_size : (page + 1) * page_size]

    lines = [f"📋 <b>债券基金监控列表</b>（共 {len(rules)} 只，第 {page + 1}/{total_pages} 页）\n"]
    keyboard: list[list[InlineKeyboardButton]] = []

    for r in chunk:
        rid = int(r["id"])
        bmeta = get_bucket_meta(r["bucket"])
        status_icon = "✅" if r["is_active"] else "⏸"
        score_str = f"{float(r['last_score']):.1f}" if r["last_score"] is not None else "-"
        lvl = r["last_level"] or "-"
        lvl_emoji = level_emoji(lvl) if lvl != "-" else "▫️"
        risk_tag = " 🚨预警" if r.get("last_risk_flag") else ""
        pure_tag = "" if r.get("is_pure_bond", 1) else " [含权/待确认]"
        dt_str = r.get("last_nav_date") or "-"

        lines.append(
            f"{status_icon} <b>#{rid} {_esc(r.get('fund_name') or r['fund_code'])}</b> "
            f"(<code>{_esc(r['fund_code'])}</code>){pure_tag}\n"
            f"   桶: {_esc(bmeta.label)} | 阈值: {float(r['min_score']):.0f} | "
            f"最新: <b>{score_str}</b> {lvl_emoji}{_esc(lvl)}{risk_tag} ({_esc(dt_str)})"
        )

        row_btns = [
            InlineKeyboardButton(f"🔍 #{rid}", callback_data=f"bond:check:{rid}"),
        ]
        snap_row = latest_snapshots.get(rid)
        if snap_row is not None:
            row_btns.append(InlineKeyboardButton("📊 明细", callback_data=f"bond:detail:{snap_row['id']}"))
        toggle_label = "⏸ 暂停" if r["is_active"] else "▶️ 恢复"
        row_btns.append(InlineKeyboardButton(toggle_label, callback_data=f"bond:toggle:{rid}:{page}"))
        row_btns.append(InlineKeyboardButton("🗑 删", callback_data=f"bond:delask:{rid}:{page}"))
        keyboard.append(row_btns)

    nav_btns: list[InlineKeyboardButton] = []
    if page > 0:
        nav_btns.append(InlineKeyboardButton("⬅️ 上一页", callback_data=f"bond:page:{page - 1}"))
    if page + 1 < total_pages:
        nav_btns.append(InlineKeyboardButton("下一页 ➡️", callback_data=f"bond:page:{page + 1}"))
    if nav_btns:
        keyboard.append(nav_btns)

    return "\n".join(lines), InlineKeyboardMarkup(keyboard)


def split_html_messages(
    lines: list[str],
    max_chars: int = MAX_TELEGRAM_CHARS,
    continuation_header: str = "",
) -> list[str]:
    """Split a list of HTML lines into message chunks each <= max_chars at line boundaries."""
    if not lines:
        return []
    chunks: list[str] = []
    cur_lines: list[str] = []
    cur_len = 0

    for line in lines:
        # Ensure an abnormally long single line still respects max_chars
        sub_lines = (
            [line[i : i + max_chars] for i in range(0, len(line), max_chars)]
            if len(line) > max_chars
            else [line]
        )
        for seg in sub_lines:
            add_len = len(seg) + (1 if cur_lines else 0)
            if cur_lines and cur_len + add_len > max_chars:
                chunks.append("\n".join(cur_lines))
                if continuation_header:
                    cur_lines = [continuation_header, seg]
                    cur_len = len(continuation_header) + 1 + len(seg)
                else:
                    cur_lines = [seg]
                    cur_len = len(seg)
            else:
                cur_lines.append(seg)
                cur_len += add_len

    if cur_lines:
        chunks.append("\n".join(cur_lines))
    return chunks


def _qual_badge(qualification: str) -> str:
    if qualification == QUAL_EQUITY_HYBRID:
        return " [含权]"
    if qualification == QUAL_UNVERIFIED:
        return " [仓位待确认]"
    return ""


def format_daily_briefing_chunks(
    overview: Optional[MacroOverview],
    evaluated_items: list[tuple[dict[str, Any], BondSnapshot, Optional[str]]],
    failed_items: list[tuple[dict[str, Any], str]],
    header_tag: str = "📊 <b>每日债基机会与风控简报</b>",
    max_chars: int = MAX_TELEGRAM_CHARS,
    *,
    opportunity_title: str = "今日达标配置窗口",
) -> list[str]:
    """Format priority-sorted daily briefing split safely within Telegram message length limits."""
    lines = [header_tag]

    if overview is not None:
        repo_lag = (
            f" [缓存:{_esc(overview.repo_date)}]"
            if overview.repo_date and overview.repo_date < overview.date
            else ""
        )
        lines.append(
            f"🏦 中债 ({_esc(overview.date)}): "
            f"1Y <code>{_fmt_num(overview.tsy_y1, '.2f', '%')}</code> | "
            f"3Y <code>{_fmt_num(overview.tsy_y3, '.2f', '%')}</code> | "
            f"5Y <code>{_fmt_num(overview.tsy_y5, '.2f', '%')}</code> | "
            f"10Y <code>{_fmt_num(overview.tsy_y10, '.2f', '%')}</code>"
        )
        lines.append(
            f"💧 FDR007_MA20 <code>{_fmt_num(overview.fdr007_ma20, '.2f', '%')}</code>{repo_lag} | "
            f"AAA3Y信用利差 <code>{_fmt_num(overview.credit_3y_bps, '.0f', 'bps')}</code> "
            f"(3Y分位 {_fmt_pct01(overview.credit_3y_pct3y)})"
        )

    sorted_items = sorted(
        evaluated_items,
        key=lambda item: (
            not item[1].is_stale,
            item[1].qualification == QUAL_PURE_BOND,
            item[1].score,
        ),
        reverse=True,
    )

    opportunities = [
        (r, s, note)
        for r, s, note in sorted_items
        if is_opportunity_eligible(
            s.score,
            s.effective_level,
            float(r["min_score"]),
            qualification=s.qualification,
            is_stale=s.is_stale,
        )
    ]
    stale_items = [(r, s, note) for r, s, note in sorted_items if s.is_stale]
    fresh_risks = [(r, s, note) for r, s, note in sorted_items if s.risk_flag and not s.is_stale]
    non_pure_items = [(r, s) for r, s, _ in sorted_items if s.qualification != QUAL_PURE_BOND]

    if opportunities:
        lines.append(f"\n🎯 <b>{opportunity_title}</b>:")
        for r, s, note in opportunities:
            tag = f" [{_esc(note)}]" if note else ""
            lines.append(
                f"• #{r['id']} {_esc(s.fund_name)}: <b>{s.score:.1f}</b> "
                f"{level_emoji(s.effective_level)}{s.effective_level}{tag}"
            )

    if stale_items:
        lines.append("\n⏳ <b>今日数据待更新（展示最新可用日期，暂不触发告警/不推进基线）</b>:")
        for r, s, _ in stale_items:
            lines.append(
                f"• #{r['id']} {_esc(s.fund_name)} (<code>{_esc(s.fund_code)}</code>): "
                f"{_esc('；'.join(s.stale_reasons))}"
            )

    if fresh_risks:
        lines.append("\n🚨 <b>战术风险预警（规避追高/留意回撤）</b>:")
        for r, s, _ in fresh_risks:
            lines.append(
                f"• #{r['id']} {_esc(s.fund_name)}{_qual_badge(s.qualification)}: "
                f"{_esc('、'.join(s.risk_reasons))} "
                f"(Carry {_fmt_num(s.carry_bps, '+.0f', 'bps')}, 偏离MA60 {_fmt_num(s.yield_vs_ma60_bps, '+.1f', 'bps')})"
            )

    if non_pure_items:
        lines.append("\n⚠️ <b>纯债资格提示（已自动排除出纯债入场提醒）</b>:")
        for r, s in non_pure_items:
            lines.append(
                f"• #{r['id']} {_esc(s.fund_name)}{_qual_badge(s.qualification)}: "
                f"{_esc(s.equity_warning or '')}"
            )

    if sorted_items:
        lines.append("\n📋 <b>全部监控优先级排序</b>:")
        for r, s, note in sorted_items:
            risk_badge = " 🚨" if s.risk_flag else ""
            cap_badge = " 🛡锁" if s.knife_capped else ""
            stale_badge = f" [待更新:{s.nav_date}]" if s.is_stale else ""
            qual_badge = _qual_badge(s.qualification)
            delta_txt = _fmt_delta(s.score_delta)
            note_txt = f" ({_esc(note)})" if note else ""
            lines.append(
                f"• <b>{s.score:.1f}</b>{delta_txt} {level_emoji(s.effective_level)}{s.effective_level}"
                f"{cap_badge}{risk_badge}{stale_badge} "
                f"| #{r['id']} {_esc(s.fund_name)} (<code>{_esc(s.fund_code)}</code>){qual_badge}"
                f" | Carry {_fmt_num(s.carry_bps, '+.0f', 'bps')}{note_txt}"
            )

    if failed_items:
        lines.append("\n⚠️ <b>以下基金本次更新失败</b>:")
        for r, err in failed_items:
            lines.append(
                f"• #{r['id']} {_esc(r.get('fund_name') or r['fund_code'])} (<code>{_esc(r['fund_code'])}</code>): "
                f"{_esc(err)} — 可发送 <code>/bondcheck {r['id']}</code> 重试"
            )

    return split_html_messages(lines, max_chars=max_chars, continuation_header=f"{header_tag}（续）")


def format_daily_briefing(
    overview: Optional[MacroOverview],
    evaluated_items: list[tuple[dict[str, Any], BondSnapshot, Optional[str]]],
    failed_items: list[tuple[dict[str, Any], str]],
    header_tag: str = "📊 <b>每日债基机会与风控简报</b>",
) -> str:
    """Format daily briefing as a single joined string (for callers expecting str)."""
    return "\n\n".join(
        format_daily_briefing_chunks(overview, evaluated_items, failed_items, header_tag=header_tag)
    )
