"""HTML message formatters and inline keyboards for Bond Opportunity Bot."""

from __future__ import annotations

import html
import json
import re
from typing import Any, Optional

from telegram import InlineKeyboardButton, InlineKeyboardMarkup

from .config import OPPORTUNITY_LEVEL_ACTIONS, OPPORTUNITY_LEVEL_LABELS
from .intraday import IntradayMarket, Review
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


def _bps_to_pct(bps: Optional[float], signed: bool = False) -> str:
    if bps is None:
        return "-"
    pct = bps / 100.0
    return f"{pct:+.2f}%" if signed else f"{pct:.2f}%"


def _human_risk_reason(reason: str) -> str:
    mapping = {
        "利率急下过热": "短期涨得太急（谨防回调）",
        "低估负Carry追高": "利率偏低且倒挂（追高易回撤）",
        "信用利差极度压缩": "信用债性价比偏低（利差过窄）",
    }
    return mapping.get(reason, reason)


def _human_trigger_note(note: Optional[str]) -> str:
    if not note:
        return ""
    parts: list[str] = []
    for seg in note.split("、"):
        if seg == "进入风险预警":
            parts.append("新增")
        elif seg == "触发风险预警":
            parts.append("防追高提醒")
        elif seg == "跨阈值达标":
            parts.append("新达可买线")
        elif seg == "首次达标":
            parts.append("首次达可买线")
        elif seg.startswith("等级升至 "):
            lvl = seg.split(" ", 1)[1]
            parts.append(f"升至{OPPORTUNITY_LEVEL_LABELS.get(lvl, lvl)}")
        else:
            parts.append(seg)
    return "、".join(parts)


NEUTRAL_LEVEL_LABELS = {
    "NEUTRAL": "评分偏低",
    "WATCH": "评分中等",
    "MODERATE": "评分偏高",
    "STRONG": "评分高",
    "RARE": "评分极高",
}


def _level_display(level: str, *, actionable: bool = True) -> tuple[str, str]:
    if actionable:
        return level_emoji(level), OPPORTUNITY_LEVEL_LABELS.get(level, level)
    return "▫️", NEUTRAL_LEVEL_LABELS.get(level, level)


def format_level_badge(
    level: str, knife_capped: bool = False, *, actionable: bool = True
) -> str:
    emoji, label = _level_display(level, actionable=actionable)
    suffix = " [防接飞刀封顶]" if knife_capped else ""
    return f"{emoji} <b>{_esc(label)}</b>{suffix}"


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
        f"🏦 <b>债市水温全景（中债曲线）</b> ({_esc(overview.date)})",
        f"• 1年国债: <code>{_fmt_num(overview.tsy_y1, '.2f', '%')}</code> (近3年 {_fmt_pct01(overview.tsy_y1_pct3y)} 分位)",
        f"• 3年国债: <code>{_fmt_num(overview.tsy_y3, '.2f', '%')}</code> (近3年 {_fmt_pct01(overview.tsy_y3_pct3y)} 分位)",
        f"• 5年国债: <code>{_fmt_num(overview.tsy_y5, '.2f', '%')}</code> (近3年 {_fmt_pct01(overview.tsy_y5_pct3y)} 分位)",
        f"• 10年国债: <code>{_fmt_num(overview.tsy_y10, '.2f', '%')}</code> (近3年 {_fmt_pct01(overview.tsy_y10_pct3y)} 分位)",
        f"• 30年国债: <code>{_fmt_num(overview.tsy_y30, '.2f', '%')}</code>",
        f"• 资金成本(FDR007): <code>{_fmt_num(overview.fdr007, '.2f', '%')}</code> (近20日均 {_fmt_num(overview.fdr007_ma20, '.2f', '%')}){repo_lag}",
        f"• AAA 3年信用利差: <code>{_bps_to_pct(overview.credit_3y_bps)}</code> (近3年 {_fmt_pct01(overview.credit_3y_pct3y)} 分位)",
        f"• AAA 5年信用利差: <code>{_bps_to_pct(overview.credit_5y_bps)}</code> (近3年 {_fmt_pct01(overview.credit_5y_pct3y)} 分位)",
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
    actionable = not snap.is_stale and snap.qualification == QUAL_PURE_BOND
    delta_str = "" if snap.is_stale else _fmt_delta(snap.score_delta)
    thresh_str = f" | 提醒线 {min_score:.0f}分" if min_score is not None else ""

    lines = [
        f"📄 <b>#{rule_id} {_esc(snap.fund_name)}</b> (<code>{_esc(snap.fund_code)}</code>)",
        f"类型: {_esc(snap.bucket_label)} | 参考 {_esc(snap.tenor_label)} (<code>{_fmt_num(snap.bench_yield, '.2f', '%')}</code>)",
        f"配置评分: <b>{snap.score:.1f}/100</b>{delta_str} | {format_level_badge(snap.effective_level, snap.knife_capped, actionable=actionable)}{thresh_str}",
    ]
    if action and actionable:
        lines.append(f"配置建议: {_esc(action)}")

    if snap.is_stale:
        lines.append(f"⏳ <b>数据待更新</b>: {_esc('；'.join(snap.stale_reasons))}")
    if snap.knife_capped:
        raw_lbl = OPPORTUNITY_LEVEL_LABELS.get(snap.raw_level, snap.raw_level)
        lines.append(
            f"🛡 <b>防接飞刀保护</b>: 原评级「{_esc(raw_lbl)}」已限制为「可分批买」"
            f"（近1月利率变化 {_bps_to_pct(snap.yield_chg20_bps, signed=True)}，近5日净值 {_bps_to_pct(snap.nav_ret5_bps, signed=True)}）"
        )
    if snap.risk_flag:
        human_reasons = "、".join(_human_risk_reason(r) for r in snap.risk_reasons)
        lines.append(f"🚨 <b>防追高提醒</b>: {_esc(human_reasons)}")
    if snap.equity_warning:
        lines.append(f"⚠️ {_esc(snap.equity_warning)}")

    lines.append(
        f"分项: 利率高低 <b>{snap.yield_3y_score + snap.yield_1y_score:.1f}</b>/40 | "
        f"票息安全垫 <b>{snap.carry_score + snap.credit_spread_score:.1f}</b>/35 | "
        f"短期偏离 <b>{snap.yield_ma60_score:.1f}</b>/15 | "
        f"净值企稳 <b>{snap.stabilization_score:.1f}</b>/10"
    )
    lines.append(
        f"参考指标: 息差 <code>{_bps_to_pct(snap.carry_bps, signed=True)}</code> | "
        f"信用利差 <code>{_bps_to_pct(snap.credit_3y_bps)}</code> | "
        f"近5日涨跌 <code>{_bps_to_pct(snap.nav_ret5_bps, signed=True)}</code>"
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

    actionable = (
        not bool(data.get("is_stale"))
        and data.get("qualification", QUAL_PURE_BOND) == QUAL_PURE_BOND
    )
    lines = [
        f"🔎 <b>完整评分明细 — {_esc(data.get('fund_name', data.get('fund_code')))}</b> (<code>{_esc(data.get('fund_code'))}</code>)",
        f"风格桶: {_esc(data.get('bucket_label', ''))} | 锚定 {_esc(data.get('tenor_label', ''))}",
        f"总分: <b>{score:.1f}/100</b>{_fmt_delta(data.get('score_delta'))} | {format_level_badge(eff_level, knife_capped, actionable=actionable)}",
    ]
    if knife_capped:
        lines.append(f"• 原评级: {_esc(OPPORTUNITY_LEVEL_LABELS.get(raw_level, raw_level))}（因利率急升或净值连跌触发防接飞刀封顶）")
    if risk_reasons:
        human_reasons = "、".join(_human_risk_reason(r) for r in risk_reasons)
        lines.append(f"• 🚨 防追高提醒: {_esc(human_reasons)}")
    if data.get("equity_warning"):
        lines.append(f"• ⚠️ {_esc(data['equity_warning'])}")

    lines.extend(
        [
            "",
            "<b>一、利率高低（越划算分越高，满分 40）</b>",
            f"• 3年历史分位: <b>{y3_s:.1f}</b>/25{_d('yield_3y_score')} （当前参考利率 {_fmt_num(data.get('bench_yield'), '.2f', '%')}，高于近3年 {_fmt_pct01(data.get('yield_3y_pct'))} 的时间）",
            f"• 1年历史分位: <b>{y1_s:.1f}</b>/15{_d('yield_1y_score')} （高于近1年 {_fmt_pct01(data.get('yield_1y_pct'))} 的时间）",
            "",
            "<b>二、票息安全垫（息差与信用利差，满分 35）</b>",
            f"• 息差空间: <b>{carry_s:.1f}</b>/20{_d('carry_score')} （基准利率 - 资金成本 = {_bps_to_pct(data.get('carry_bps'), signed=True)}，资金均值={_fmt_num(data.get('fdr007_ma20'), '.2f', '%')}）",
            f"• AAA 信用利差: <b>{cs_s:.1f}</b>/15{_d('credit_spread_score')} （AAA信用债 - 国债 = {_bps_to_pct(data.get('credit_3y_bps'))}）",
            "",
            "<b>三、短期偏离（相比近3月均值，满分 15）</b>",
            f"• 偏离近60日均线: <b>{ma60_s:.1f}</b>/15{_d('yield_ma60_score')} （当前偏离 {_bps_to_pct(data.get('yield_vs_ma60_bps'), signed=True)}）",
            "",
            "<b>四、净值企稳（防接飞刀，满分 10）</b>",
            f"• 近5日复权涨跌: <b>{stab_s:.1f}</b>/10{_d('stabilization_score')} （5日涨跌 {_bps_to_pct(data.get('nav_ret5_bps'), signed=True)}，RSI14={_fmt_num(data.get('nav_rsi14'), '.1f')}）",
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
        actionable = bool(r.get("is_pure_bond", 1))
        lvl_emoji, lvl_label = (
            _level_display(lvl, actionable=actionable) if lvl != "-" else ("▫️", "-")
        )
        risk_tag = " 🚨防追高" if r.get("last_risk_flag") else ""
        pure_tag = "" if r.get("is_pure_bond", 1) else " [非纯债/待确认]"
        dt_str = r.get("last_nav_date") or "-"

        lines.append(
            f"{status_icon} <b>#{rid} {_esc(r.get('fund_name') or r['fund_code'])}</b> "
            f"(<code>{_esc(r['fund_code'])}</code>){pure_tag}\n"
            f"   [{_esc(bmeta.short_label)}] | 提醒线: {float(r['min_score']):.0f}分 | "
            f"最新: <b>{score_str}</b> {lvl_emoji}{_esc(lvl_label)}{risk_tag} ({_esc(dt_str)})"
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
    cont_prefix_len = len(continuation_header) + 1 if continuation_header else 0
    seg_budget = max(1, max_chars - cont_prefix_len)
    chunks: list[str] = []
    cur_lines: list[str] = []
    cur_len = 0

    for line in lines:
        # Fallback for an abnormally long single line: strip tags before slicing so HTML stays valid.
        if len(line) > seg_budget:
            plain = re.sub(r"<[^>]+>", "", line)
            sub_lines = [plain[i : i + seg_budget] for i in range(0, len(plain), seg_budget)]
        else:
            sub_lines = [line]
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
    header_tag: str = "📊 <b>每日债基机会简报</b>",
    max_chars: int = MAX_TELEGRAM_CHARS,
    *,
    opportunity_title: str = "今日达标配置窗口",
) -> list[str]:
    """Format priority-sorted daily briefing split safely within Telegram message length limits."""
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

    lines = [header_tag]

    conclusion_parts: list[str] = []
    if opportunities:
        conclusion_parts.append(f"{len(opportunities)} 只进入可买区间")
    if fresh_risks:
        conclusion_parts.append(f"{len(fresh_risks)} 只防追高（新钱暂缓）")
    if stale_items:
        conclusion_parts.append(f"{len(stale_items)} 只待今晚净值更新")
    if not opportunities and not fresh_risks and evaluated_items:
        if stale_items:
            conclusion = f"已出净值的基金暂无新买点（已有继续持有）；另有 {len(stale_items)} 只待更新净值"
        else:
            conclusion = "暂无适合新买入的债基，存量继续持有、新钱先观望"
    elif not evaluated_items and failed_items:
        conclusion = f"今日拉取失败 {len(failed_items)} 只，请稍后重试"
    else:
        if not opportunities and fresh_risks:
            conclusion_parts.insert(0, "暂无买点")
        conclusion = "；".join(conclusion_parts) or "监控数据已更新"
    lines.append(f"💡 <b>今日结论</b>: {_esc(conclusion)}")

    if overview is not None:
        repo_lag = (
            f" [缓存:{_esc(overview.repo_date[5:])}]"
            if overview.repo_date and overview.repo_date < overview.date
            else ""
        )
        lines.append(
            f"🏦 债市水温 ({_esc(overview.date)}): "
            f"国债 1年 <code>{_fmt_num(overview.tsy_y1, '.2f', '%')}</code> | "
            f"3年 <code>{_fmt_num(overview.tsy_y3, '.2f', '%')}</code> | "
            f"5年 <code>{_fmt_num(overview.tsy_y5, '.2f', '%')}</code> | "
            f"10年 <code>{_fmt_num(overview.tsy_y10, '.2f', '%')}</code>"
        )
        lines.append(
            f"💧 资金成本 <code>{_fmt_num(overview.fdr007_ma20, '.2f', '%')}</code>{repo_lag} | "
            f"信用利差 <code>{_bps_to_pct(overview.credit_3y_bps)}</code> "
            f"(近3年{_fmt_pct01(overview.credit_3y_pct3y)}分位)"
        )

    eligible_ids = {r["id"] for r, _, _ in opportunities}
    groups: dict[str, list[str]] = {}
    for r, s, note in sorted_items:
        if s.is_stale:
            continue
        short_label = get_bucket_meta(s.bucket).short_label
        emoji, label = _level_display(s.effective_level, actionable=s.qualification == QUAL_PURE_BOND)
        heading = f"[{short_label}]"
        if r["id"] in eligible_ids:
            heading += f" 🎯{opportunity_title}"
        if s.risk_flag:
            heading += " ⚠️防追高"
        else:
            heading += f" {emoji}{label}"
        if s.carry_bps is not None:
            heading += f" · 息差 {_bps_to_pct(s.carry_bps, signed=True)}"
        if s.risk_flag:
            reasons = "、".join(_human_risk_reason(reason) for reason in s.risk_reasons)
            if reasons:
                heading += f"\n{reasons}"
            if s.yield_vs_ma60_bps is not None:
                heading += f" · 利率较近3月均值 {_bps_to_pct(s.yield_vs_ma60_bps, signed=True)}"

        badges = _qual_badge(s.qualification)
        if s.knife_capped:
            badges += " 🛡防追跌封顶"
        if note:
            badges += f" · {_esc(_human_trigger_note(note))}"
        groups.setdefault(heading, []).append(
            f"• #{r['id']} {_esc(s.fund_name)} (<code>{_esc(s.fund_code)}</code>) "
            f"<b>{s.score:.1f}分</b>{_fmt_delta(s.score_delta)}{badges}"
        )

    cont_header = f"{header_tag}（续）"
    # Keep the shared risk context on every page of a large group.
    budget = max_chars - len("\n".join(lines)) - 1
    for heading, rows in groups.items():
        title = f"\n<b>{_esc(heading)}</b>"
        block = title
        for row in rows:
            if block != title and len(block) + 1 + len(row) > budget:
                lines.append(block)
                budget = max_chars - len(cont_header) - 1
                block = title
            block += f"\n{row}"
        lines.append(block)
        budget = max_chars - len(cont_header) - 1

    if stale_items:
        lines.append("\n⏳ <b>今日数据待更新（暂不触发告警，稍后自动补查）</b>:")
        grouped: dict[str, list[str]] = {}
        for r, s, _ in stale_items:
            reason_key = "；".join(s.stale_reasons) or f"净值仍停留在 {s.nav_date}"
            grouped.setdefault(reason_key, []).append(
                f"#{r['id']} {_esc(s.fund_name)} (<code>{_esc(s.fund_code)}</code>)"
            )
        line_budget = max(120, max_chars - len(cont_header) - 2)
        for reason_key, fund_strs in grouped.items():
            prefix = f"• {_esc(reason_key)}："
            cont_prefix = (
                f"• {_esc(reason_key)}（续）："
                if len(reason_key) + 6 <= line_budget // 2
                else "  "
            )
            cur_line = prefix
            has_items = False
            for entry in fund_strs:
                sep = "、" if has_items else ""
                if has_items and len(cur_line) + len(sep) + len(entry) > line_budget:
                    lines.append(cur_line)
                    cur_line = f"{cont_prefix}{entry}"
                else:
                    cur_line = f"{cur_line}{sep}{entry}"
                has_items = True
            if has_items:
                lines.append(cur_line)

    if non_pure_items:
        lines.append("\n⚠️ <b>纯债资格提示（已自动排除出纯债买入提醒）</b>:")
        for r, s in non_pure_items:
            lines.append(
                f"• #{r['id']} {_esc(s.fund_name)}{_qual_badge(s.qualification)}: "
                f"{_esc(s.equity_warning or '')}"
            )

    if failed_items:
        lines.append("\n⚠️ <b>以下基金本次更新失败</b>:")
        for r, err in failed_items:
            lines.append(
                f"• #{r['id']} {_esc(r.get('fund_name') or r['fund_code'])} (<code>{_esc(r['fund_code'])}</code>): "
                f"{_esc(err)} — 可发送 <code>/bondcheck {r['id']}</code> 重试"
            )

    return split_html_messages(lines, max_chars=max_chars, continuation_header=cont_header)


def format_daily_briefing(
    overview: Optional[MacroOverview],
    evaluated_items: list[tuple[dict[str, Any], BondSnapshot, Optional[str]]],
    failed_items: list[tuple[dict[str, Any], str]],
    header_tag: str = "📊 <b>每日债基机会简报</b>",
) -> str:
    """Format daily briefing as a single joined string (for callers expecting str)."""
    return "\n\n".join(
        format_daily_briefing_chunks(overview, evaluated_items, failed_items, header_tag=header_tag)
    )


def format_intraday_chunks(
    prev: str, market: IntradayMarket | None, reviews: list[Review], skipped: int,
) -> list[str]:
    header = "🔔 <b>债基申购参考</b>"
    hits = sum(item.eligible for item in reviews)
    added = sum(bool(item.new_risks) for item in reviews)
    lines = [header, f"📋 {prev} 正式评分 · {len(reviews)} 只中 {hits} 只达标"]
    if not reviews:
        return [f"{header}\n{prev} 缺少有效纯债评分，未完成风险复核。"]
    if market is None:
        lines.append("⚠️ 盘中行情缺失或延迟，未完成风险复核")
    else:
        lines.append(f"🏦 国债 {market.treasury_time:%H:%M} · 较上个交易日中债日终")
        points = []
        for year in (1, 3, 5, 10):
            key = f"tsy_y{year}"
            value = market.current[key]
            delta = (value - market.previous[key]) * 100
            points.append(f"{year}年 {value:.2f}% ({delta:+.1f}BP)")
        lines.extend([" | ".join(points[:2]), " | ".join(points[2:])])
        lines.append(f"AAA 中票 {market.credit_time:%H:%M} · 信用利差 {market.current['credit_3y_bps']:.1f}BP"
                     f" · FDR007 {market.current['fdr007']:.2f}%")
        missing = [f"#{r.rule_id}" for r in reviews if r.missing_rsi]
        if added:
            lines.append(f"⚠️ 盘中新增防追高 {added} 只")
        elif not missing:
            lines.append("已复核基金无新增防追高")
        if missing:
            lines.append("净值 RSI 不足，未复核过热风险 " + " ".join(missing))

    continuation = header + f"（续 · {prev} 正式评分）"
    groups = {}
    for item in reviews:
        key = (item.bucket, item.eligible, item.new_risks, bool(item.risks))
        groups.setdefault(key, []).append(item)
    for (bucket, eligible, new_risks, risk), items in groups.items():
        label = get_bucket_meta(bucket).short_label
        if eligible or new_risks:
            status = " · 上期达标" if eligible else ""
            if new_risks:
                status += " · ⚠️ 新增" + "、".join(map(_human_risk_reason, new_risks))
            elif risk:
                status += " · ⚠️ 仍有追高风险"
            title = f"<b>{label}{status}</b>"
            rows = [f"• #{item.rule_id} {_esc(item.name)} {item.score:.1f}分" for item in items]
            lines.extend(split_html_messages(
                [title, *rows], max_chars=MAX_TELEGRAM_CHARS - len(continuation) - 1,
                continuation_header=title,
            ))
        else:
            scores = [item.score for item in items]
            span = f"{min(scores):.1f}"
            if max(scores) != min(scores):
                span += f"～{max(scores):.1f}"
            badge = " ⚠️ 防追高" if risk else ""
            lines.append(f"• {label} ×{len(scores)} · {span}分{badge}")
            if risk and any(r.bucket == bucket and not r.risks for r in reviews):
                lines.append("防追高编号 " + " ".join(f"#{r.rule_id}" for r in items))
    if skipped:
        lines.append(f"另有 {skipped} 只缺少有效纯债评分，未参与复核")
    lines.append("盘中仅复核风险，今日评分待净值更新。")
    return split_html_messages(lines, continuation_header=continuation)
