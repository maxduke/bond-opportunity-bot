"""Scheduled daily briefing and smart-trigger alert job."""

from __future__ import annotations

import asyncio
import json
import logging
import sqlite3
from datetime import date, datetime
from typing import Any, Optional
from zoneinfo import ZoneInfo

from requests.exceptions import ConnectionError as RequestConnectionError, HTTPError, Timeout as RequestTimeout
from telegram.constants import ParseMode
from telegram.ext import ContextTypes

from .bond_data import (
    async_ensure_fund_fresh,
    async_ensure_macro_fresh,
    load_fund_meta_row,
    load_fund_nav,
    load_yield_wide,
)
from .config import ADMIN_USER_ID, DATA_CACHE_TTL_HOURS, STALE_RETRY_DELAY_SECONDS
from .database import (
    get_briefing_mode,
    get_db,
    get_latest_snapshot,
    get_rule,
    list_briefing_subscribers,
    list_user_rules,
    save_snapshot,
    update_rule_baseline,
    update_rule_observation,
)
from .formatters import format_daily_briefing_chunks, format_intraday_chunks
from .intraday import IntradayMarket, Review, fetch_intraday_market
from .market import async_is_trading_day, expected_scoring_date
from .presets import get_bond_preset, infer_bucket
from .scoring import (
    LEVEL_RANK,
    QUAL_PURE_BOND,
    BondSnapshot,
    classify_level,
    evaluate_latest_snapshot,
    extract_macro_overview,
    is_opportunity_eligible,
    prepare_macro_features,
    snapshot_knife_gate,
)

logger = logging.getLogger(__name__)
SHANGHAI_TZ = ZoneInfo("Asia/Shanghai")


def _parse_risk_reasons(raw: Optional[str]) -> set[str]:
    if not raw:
        return set()
    return {part.strip() for part in str(raw).split(",") if part.strip()}


def _has_new_risk_trigger(rule: dict[str, Any], snap: BondSnapshot) -> Optional[str]:
    base_risk = rule.get("alert_baseline_risk_flag")
    if base_risk is None:
        return "触发风险预警" if snap.risk_flag else None
    cur_reasons = set(snap.risk_reasons) if snap.risk_flag else set()
    raw_base_reasons = rule.get("alert_baseline_risk_reasons")
    if raw_base_reasons is not None:
        if cur_reasons - _parse_risk_reasons(raw_base_reasons):
            return "进入风险预警"
        return None
    if not bool(base_risk) and snap.risk_flag:
        return "进入风险预警"
    return None


def evaluate_smart_trigger(rule: dict[str, Any], snap: BondSnapshot) -> Optional[str]:
    """Determine whether a fresh rule snapshot merits a smart-mode push notification."""
    if snap.is_stale:
        return None

    risk_trigger = _has_new_risk_trigger(rule, snap)
    if snap.qualification != QUAL_PURE_BOND:
        return risk_trigger

    min_score = float(rule["min_score"])
    base_score = rule.get("alert_baseline_score")
    base_level = rule.get("alert_baseline_level")

    cur_eligible = snap.eligible(min_score)
    if base_score is None:
        base_eligible = False
    else:
        b_score = float(base_score)
        b_level = str(base_level or classify_level(b_score))
        base_eligible = is_opportunity_eligible(
            b_score, b_level, min_score, qualification=rule["alert_baseline_qual"],
            risk_flag=bool(rule.get("alert_baseline_risk_flag")),
        )

    reasons: list[str] = []
    if base_score is None:
        if cur_eligible:
            reasons.append("首次达标")
    else:
        if not base_eligible and cur_eligible:
            reasons.append("跨阈值达标")

    if cur_eligible and base_eligible and base_level is not None:
        if LEVEL_RANK.get(snap.effective_level, 0) > LEVEL_RANK.get(str(base_level), 0):
            reasons.append("评分升级")

    if risk_trigger:
        reasons.append(risk_trigger)

    return "、".join(reasons) if reasons else None


def _reason_in_hysteresis(reason: str, snap: BondSnapshot) -> bool:
    """Keep a previously active risk reason sticky inside its buffer zone to avoid flapping."""
    if reason == "利率急下过热":
        return (
            snap.yield_vs_ma60_bps is not None
            and snap.yield_vs_ma60_bps <= -9.0
            and snap.nav_rsi14 is not None
            and snap.nav_rsi14 >= 65.0
        )
    if reason == "低估负Carry追高":
        return (
            snap.yield_3y_pct is not None
            and snap.yield_3y_pct <= 0.15
            and snap.carry_bps is not None
            and snap.carry_bps <= 5.0
            and snap.yield_vs_ma60_bps is not None
            and snap.yield_vs_ma60_bps <= -5.0
        )
    if reason == "信用利差极度压缩":
        return (
            snap.credit_3y_bps is not None
            and snap.credit_3y_bps <= 27.0
            and snap.yield_1y_pct is not None
            and snap.yield_1y_pct <= 0.23
        )
    return False


def _is_duplicate_stale_snapshot(prev_snap: Optional[dict[str, Any]], snap: BondSnapshot) -> bool:
    """Return True only when both snapshot state and diagnostics match the persisted stale row."""
    if not snap.is_stale or prev_snap is None:
        return False
    raw_bd = prev_snap.get("breakdown_json")
    try:
        prev_bd = json.loads(raw_bd) if isinstance(raw_bd, str) else dict(raw_bd or {})
    except (TypeError, ValueError):
        return False
    if not isinstance(prev_bd, dict):
        return False

    raw_prev_score = prev_snap.get("score")
    if raw_prev_score is None or round(float(raw_prev_score), 1) != round(float(snap.score), 1):
        return False

    if not (
        prev_snap.get("nav_date") == snap.nav_date
        and prev_snap.get("macro_date") == snap.macro_date
        and prev_snap.get("raw_level") == snap.raw_level
        and prev_snap.get("effective_level") == snap.effective_level
        and bool(prev_snap.get("knife_capped")) == bool(snap.knife_capped)
        and bool(prev_snap.get("risk_flag")) == bool(snap.risk_flag)
        and (prev_snap.get("risk_reasons") or "") == ",".join(snap.risk_reasons)
        and (prev_snap.get("equity_warning") or None) == snap.equity_warning
        and bool(prev_bd.get("is_stale")) == bool(snap.is_stale)
        and list(prev_bd.get("stale_reasons") or []) == list(snap.stale_reasons)
        and prev_bd.get("qualification") == snap.qualification
    ):
        return False

    for key, val in (
        ("yield_3y_score", snap.yield_3y_score),
        ("yield_1y_score", snap.yield_1y_score),
        ("carry_score", snap.carry_score),
        ("credit_spread_score", snap.credit_spread_score),
        ("yield_ma60_score", snap.yield_ma60_score),
        ("stabilization_score", snap.stabilization_score),
    ):
        prev_val = prev_bd.get(key)
        if prev_val is None or round(float(prev_val), 1) != round(float(val), 1):
            return False
    return True


def _retryable_fetch_error(error: Exception) -> bool:
    if isinstance(error, (TimeoutError, RequestTimeout, RequestConnectionError)):
        return True
    return (
        isinstance(error, HTTPError) and error.response is not None
        and (error.response.status_code == 429 or 500 <= error.response.status_code < 600)
    )


def _schedule_catchup(
    context: ContextTypes.DEFAULT_TYPE,
    target_date: str,
    pending: dict[int, set[int]],
) -> None:
    if (
        not pending or STALE_RETRY_DELAY_SECONDS <= 0 or getattr(context, "job_queue", None) is None
        or context.bot_data.get("stale_retry_scheduled_date") == target_date
    ):
        return
    context.job_queue.run_once(
        daily_briefing_job,
        when=STALE_RETRY_DELAY_SECONDS,
        name=f"bond_stale_retry_{target_date}",
        data={"is_catchup": True, "target_date": target_date, "target_rules_by_user": pending},
    )
    context.bot_data["stale_retry_scheduled_date"] = target_date
    logger.info("已为 %s 安排 %ds 后的单次行情补查。", target_date, STALE_RETRY_DELAY_SECONDS)


async def daily_briefing_job(context: ContextTypes.DEFAULT_TYPE) -> None:
    """Serialize regular runs and catch-up so the latter sees committed delivery dates."""
    async with context.bot_data.setdefault("briefing_lock", asyncio.Lock()):
        await _run_briefing(context)


async def _run_briefing(context: ContextTypes.DEFAULT_TYPE) -> None:
    job_obj = getattr(context, "job", None)
    job_data = getattr(job_obj, "data", None) or {}
    is_catchup = bool(job_data.get("is_catchup", False))
    catchup_date: Optional[str] = job_data.get("target_date")
    target_rules_by_user: Optional[dict[int, set[int]]] = job_data.get("target_rules_by_user")

    now = datetime.now(SHANGHAI_TZ)
    today_iso = now.date().isoformat()
    if is_catchup and catchup_date and today_iso != catchup_date:
        logger.info("已跨日 (%s -> %s)，跳过前一交易日的延迟补查。", catchup_date, today_iso)
        return

    trading = await async_is_trading_day(now.date())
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
    user_rules: dict[int, list[dict[str, Any]]] = {}
    for sub in list_briefing_subscribers(conn=conn):
        uid = int(sub["user_id"])
        rules = list_user_rules(uid, active_only=True, conn=conn)
        if is_catchup:
            allowed_ids = (target_rules_by_user or {}).get(uid, set())
            rules = [
                r for r in rules if r["id"] in allowed_ids and r["last_pushed_date"] != today_iso
            ]
        if rules:
            user_rules[uid] = rules
    if not user_rules:
        return

    try:
        await async_ensure_macro_fresh(
            conn, ttl_hours=DATA_CACHE_TTL_HOURS, required_date=today_iso
        )
        wide = await asyncio.to_thread(load_yield_wide, conn)
        macro_df = prepare_macro_features(wide)
        overview = extract_macro_overview(macro_df)
    except Exception as exc:
        logger.exception("简报同步中债数据失败")
        if not is_catchup and _retryable_fetch_error(exc):
            _schedule_catchup(context, today_iso, {
                uid: {r["id"] for r in rules} for uid, rules in user_rules.items()
            })
        if ADMIN_USER_ID is not None:
            try:
                await context.bot.send_message(
                    chat_id=ADMIN_USER_ID,
                    text=f"❌ 债基简报同步中债收益率失败: {exc}",
                )
            except Exception:
                pass
        return

    unique_codes = {r["fund_code"] for rules in user_rules.values() for r in rules}
    fund_cache: dict[str, tuple[Optional[dict[str, Any]], Any, Optional[Exception]]] = {}
    for code in sorted(unique_codes):
        try:
            await async_ensure_fund_fresh(
                conn, code, ttl_hours=DATA_CACHE_TTL_HOURS, required_date=today_iso
            )
            meta = await asyncio.to_thread(load_fund_meta_row, conn, code)
            nav_df = await asyncio.to_thread(load_fund_nav, conn, code)
            fund_cache[code] = (meta, nav_df, None)
        except Exception as exc:
            fund_cache[code] = (None, None, exc)

    pending_stale_by_user: dict[int, set[int]] = {}

    for uid, rules in user_rules.items():
        mode = get_briefing_mode(uid, conn=conn)
        if mode not in ("on", "smart"):
            continue

        evaluated_items: list[tuple[dict[str, Any], BondSnapshot, Optional[str]]] = []
        failed_items: list[tuple[dict[str, Any], str]] = []

        for rule in rules:
            fresh_rule = get_rule(rule["id"], conn=conn)
            if fresh_rule is None or not fresh_rule["is_active"]:
                continue

            code = str(fresh_rule["fund_code"])
            meta, nav_df, err = fund_cache[code]
            if err is not None or nav_df is None or nav_df.empty:
                failed_items.append((fresh_rule, (str(err) or type(err).__name__) if err else "净值数据为空"))
                if not is_catchup and err is not None and _retryable_fetch_error(err):
                    pending_stale_by_user.setdefault(uid, set()).add(fresh_rule["id"])
                continue

            try:
                preset = get_bond_preset(code)
                fund_name = (meta or {}).get("name") or fresh_rule.get("fund_name") or code
                stock_pct = (meta or {}).get("stock_pct")
                bucket = fresh_rule.get("bucket") or (
                    preset.bucket
                    if preset
                    else infer_bucket(
                        fund_name, (meta or {}).get("fund_type"), (meta or {}).get("benchmark_text")
                    )
                )
                prev_snap = get_latest_snapshot(fresh_rule["id"], conn=conn)
                snap = evaluate_latest_snapshot(
                    fund_code=code,
                    fund_name=fund_name,
                    bucket=bucket,
                    nav_df=nav_df,
                    macro_df=macro_df,
                    stock_pct=float(stock_pct) if stock_pct is not None else None,
                    preset_is_pure=(preset.is_pure_bond if preset is not None else None),
                    expected_date=today_iso,
                    prev_snapshot=prev_snap,
                    fund_type=(meta or {}).get("fund_type"),
                )
                if snap.is_stale and not is_catchup:
                    pending_stale_by_user.setdefault(uid, set()).add(fresh_rule["id"])
                trigger_note = evaluate_smart_trigger(fresh_rule, snap)

                update_rule_observation(
                    fresh_rule["id"],
                    snap.score,
                    snap.effective_level,
                    snap.risk_flag,
                    snap.nav_date,
                    snap.fund_name,
                    is_pure_bond=(snap.qualification == QUAL_PURE_BOND),
                    conn=conn,
                )
                if not _is_duplicate_stale_snapshot(prev_snap, snap):
                    save_snapshot(
                        fresh_rule["id"],
                        uid,
                        snap,
                        is_alert=(mode == "smart" and trigger_note is not None),
                        conn=conn,
                    )
                evaluated_items.append((fresh_rule, snap, trigger_note))
            except Exception as exc:
                failed_items.append((fresh_rule, str(exc)))

        if not evaluated_items and not failed_items:
            continue

        smart_triggered = any(note is not None for _, _, note in evaluated_items) or bool(failed_items)
        if is_catchup:
            has_newly_fresh = any(not s.is_stale for _, s, _ in evaluated_items)
            should_send = (mode == "on" and (has_newly_fresh or bool(failed_items))) or (
                mode == "smart" and smart_triggered
            )
            tag = (
                "🔔 <b>债基智能补查提醒</b>"
                if mode == "smart"
                else "🔄 <b>晚间延迟数据补发简报</b>"
            )
        else:
            should_send = (mode == "on") or (mode == "smart" and smart_triggered)
            tag = (
                "🔔 <b>债基智能提醒</b>"
                if mode == "smart"
                else "📊 <b>每日债基机会简报</b>"
            )

        if should_send:
            chunks = format_daily_briefing_chunks(
                overview, evaluated_items, failed_items, header_tag=tag
            )
            rule_ids = {r["id"] for r, _, _ in evaluated_items} | {r["id"] for r, _ in failed_items}
            try:
                for chunk in chunks:
                    if get_briefing_mode(uid, conn=conn) != mode or not all(
                        (get_rule(rid, conn=conn) or {}).get("is_active") for rid in rule_ids
                    ):
                        break
                    await context.bot.send_message(
                        chat_id=uid, text=chunk, parse_mode=ParseMode.HTML
                    )
                else:
                    if get_briefing_mode(uid, conn=conn) == mode:
                        _advance_baselines(conn, evaluated_items, pushed_date=today_iso)
            except Exception as exc:
                logger.warning("发送简报给用户 %s 失败（保留旧告警基线）: %s", uid, exc)
        else:
            _advance_baselines(conn, evaluated_items)

    if not is_catchup and pending_stale_by_user:
        _schedule_catchup(context, today_iso, pending_stale_by_user)


def _advance_baselines(
    conn: sqlite3.Connection,
    items: list[tuple[dict[str, Any], BondSnapshot, Optional[str]]],
    pushed_date: Optional[str] = None,
) -> None:
    for rule, snap, _ in items:
        cur = get_rule(rule["id"], conn=conn)
        if snap.is_stale or not (cur or {}).get("is_active"):
            continue
        prev_reasons = _parse_risk_reasons(cur.get("alert_baseline_risk_reasons"))
        retained = {r for r in prev_reasons if _reason_in_hysteresis(r, snap)}
        cur_reasons = set(snap.risk_reasons) if snap.risk_flag else set()
        effective_reasons = sorted(cur_reasons | retained)
        # Retain reasons for warning hysteresis, but track actual eligibility separately.
        update_rule_baseline(
            rule["id"],
            snap.score,
            snap.effective_level,
            snap.risk_flag,
            qualification=snap.qualification,
            pushed_date=pushed_date,
            risk_reasons=effective_reasons,
            conn=conn,
        )


def _intraday_reviews(
    conn: sqlite3.Connection, rules: list[dict[str, Any]], prev: str, market: IntradayMarket | None,
) -> list[Review]:
    reviews = []
    for rule in rules:
        snap = get_latest_snapshot(rule["id"], conn=conn)
        if not snap or snap["nav_date"] != prev or snap["macro_date"] != prev:
            continue
        try:
            detail = json.loads(snap["breakdown_json"])
        except (TypeError, ValueError):
            logger.warning("规则 %s 的评分明细无法解析，跳过盘中复核", rule["id"])
            continue
        if (not isinstance(detail, dict) or detail.get("is_stale")
                or detail.get("qualification") != QUAL_PURE_BOND
                or any(detail.get(k) is None for k in ("yield_chg20_bps", "yield_chg5_bps", "nav_ret5_bps"))):
            continue
        bucket = rule["bucket"]
        # The pre-upgrade close for 001021 used the same 5Y anchor and scoring.
        if detail.get("bucket") != bucket and not (
            rule["fund_code"] == "001021" and bucket == "mid_long_rate"
            and detail.get("bucket") == "mid_long_credit" and detail.get("bench_tenor") == "tsy_y5"
        ):
            continue
        hit = is_opportunity_eligible(
            snap["score"], snap["effective_level"], rule["min_score"],
            risk_flag=bool(snap["risk_flag"]) or snapshot_knife_gate(detail),
        )
        risks = market.risks(bucket, detail.get("nav_rsi14"), detail.get("nav_ret5_bps")) if market else ()
        # A reason still inside the nightly hysteresis buffer is not a new warning.
        known = _parse_risk_reasons(snap["risk_reasons"]) | _parse_risk_reasons(
            rule["alert_baseline_risk_reasons"]
        )
        reviews.append(Review(
            rule["id"], rule["fund_name"], bucket, snap["score"], hit, risks,
            tuple(reason for reason in risks if reason not in known),
            missing_rsi=detail.get("nav_rsi14") is None,
        ))
    return reviews


async def intraday_briefing_job(context: ContextTypes.DEFAULT_TYPE) -> None:
    """Read-only review. No daily refresh, snapshots, delivery markers or catch-up."""
    now = datetime.now(SHANGHAI_TZ)
    if now.hour >= 15 or await async_is_trading_day(now.date()) is not True:
        return
    conn = get_db()
    users = [sub for sub in list_briefing_subscribers(conn=conn)
             if list_user_rules(sub["user_id"], active_only=True, conn=conn)]
    if not users:
        return
    prev = await expected_scoring_date(now)
    try:
        market = await asyncio.to_thread(fetch_intraday_market, conn, now.date(), date.fromisoformat(prev))
    except Exception:
        logger.exception("盘中行情不可用，保留上个交易日达标提示")
        market = None

    for sub in users:
        uid, mode = sub["user_id"], sub["briefing_mode"]
        rules = list_user_rules(uid, active_only=True, conn=conn)
        if not rules or get_briefing_mode(uid, conn=conn) != mode:
            continue
        current = datetime.now(SHANGHAI_TZ)
        if market and not market.fresh_at(current):
            logger.warning("盘中曲线已过期，国债 %s，中票 %s", market.treasury_time, market.credit_time)
            market = None
        reviews = _intraday_reviews(conn, rules, prev, market)
        if mode == "smart" and not any(r.eligible or r.new_risks for r in reviews):
            continue
        chunks = format_intraday_chunks(prev, market, reviews, len(rules) - len(reviews))
        try:
            for index, chunk in enumerate(chunks):
                current = datetime.now(SHANGHAI_TZ)
                if current.date() != now.date() or current.hour >= 15:
                    return
                if index and (
                    get_briefing_mode(uid, conn=conn) != mode
                    or list_user_rules(uid, active_only=True, conn=conn) != rules
                    or (market and not market.fresh_at(current))
                ):
                    break
                await context.bot.send_message(chat_id=uid, text=chunk, parse_mode=ParseMode.HTML)
        except Exception:
            logger.exception("向用户 %s 发送盘中复核失败", uid)
