"""Chinese bond/equity trading calendar helper with non-blocking async checks."""

from __future__ import annotations

import asyncio
import logging
from datetime import date, datetime, time, timedelta
from typing import Optional
from zoneinfo import ZoneInfo

import akshare as ak
import pandas as pd
import pandas_market_calendars as mcal

from .bond_data import install_default_requests_timeout
from .config import AKSHARE_CALL_TIMEOUT_SECONDS

logger = logging.getLogger(__name__)
SHANGHAI_TZ = ZoneInfo("Asia/Shanghai")
CHINABOND_PUBLICATION_TIME = time(17, 30)

CHINA_CALENDAR = mcal.get_calendar("XSHG")
_LOCAL_HOLIDAYS = CHINA_CALENDAR.adhoc_holidays
LOCAL_CALENDAR_COVERAGE_START = _LOCAL_HOLIDAYS.min().date()
LOCAL_CALENDAR_COVERAGE_END = _LOCAL_HOLIDAYS.max().date()

_REMOTE_TRADE_DAYS: Optional[set[date]] = None
_REMOTE_LOADED_ON: Optional[date] = None


def _to_shanghai_date(check_date: Optional[date | datetime]) -> date:
    if check_date is None:
        return datetime.now(SHANGHAI_TZ).date()
    if isinstance(check_date, datetime):
        dt = check_date.astimezone(SHANGHAI_TZ) if check_date.tzinfo else check_date.replace(tzinfo=SHANGHAI_TZ)
        return dt.date()
    return check_date


def _load_remote_trade_days() -> Optional[set[date]]:
    global _REMOTE_TRADE_DAYS, _REMOTE_LOADED_ON
    today = datetime.now(SHANGHAI_TZ).date()
    if _REMOTE_TRADE_DAYS is not None and _REMOTE_LOADED_ON == today:
        return _REMOTE_TRADE_DAYS
    install_default_requests_timeout(AKSHARE_CALL_TIMEOUT_SECONDS)
    try:
        df = ak.calendar_trade_date_hist_sina()
        if df is None or df.empty:
            return None
        col = "trade_date" if "trade_date" in df.columns else "日期"
        if col not in df.columns:
            return None
        days = set(pd.to_datetime(df[col], errors="coerce").dropna().dt.date)
        if not days:
            return None
        _REMOTE_TRADE_DAYS = days
        _REMOTE_LOADED_ON = today
        return days
    except Exception as exc:
        logger.warning("获取在线交易日历失败: %s", exc)
        return None


def _classify_with_remote(target: date, days: Optional[set[date]]) -> Optional[bool]:
    if not days:
        return None
    if min(days) <= target <= max(days):
        return target in days
    return None


def is_trading_day(check_date: Optional[date | datetime] = None) -> Optional[bool]:
    """Synchronous trading-day check (used by scripts/tests)."""
    target = _to_shanghai_date(check_date)
    if target.weekday() >= 5:
        return False
    if LOCAL_CALENDAR_COVERAGE_START <= target <= LOCAL_CALENDAR_COVERAGE_END:
        sched = CHINA_CALENDAR.schedule(start_date=target.isoformat(), end_date=target.isoformat())
        return not sched.empty
    return _classify_with_remote(target, _load_remote_trade_days())


async def async_is_trading_day(check_date: Optional[date | datetime] = None) -> Optional[bool]:
    """Non-blocking trading-day check offloading Sina calendar requests off the event loop."""
    target = _to_shanghai_date(check_date)
    if target.weekday() >= 5:
        return False
    if LOCAL_CALENDAR_COVERAGE_START <= target <= LOCAL_CALENDAR_COVERAGE_END:
        sched = CHINA_CALENDAR.schedule(start_date=target.isoformat(), end_date=target.isoformat())
        return not sched.empty

    try:
        days = await asyncio.wait_for(
            asyncio.to_thread(_load_remote_trade_days),
            timeout=float(AKSHARE_CALL_TIMEOUT_SECONDS) + 5.0,
        )
    except Exception as exc:
        logger.warning("异步获取交易日历超时或失败: %s", exc)
        return None
    return _classify_with_remote(target, days)


async def expected_scoring_date(now: Optional[datetime] = None) -> str:
    """Latest session for which the ChinaBond daily close is due."""
    now = now or datetime.now(SHANGHAI_TZ)
    if now.tzinfo is not None:
        now = now.astimezone(SHANGHAI_TZ)
    target = now.date()
    if now.time() < CHINABOND_PUBLICATION_TIME:
        target -= timedelta(days=1)
    while await async_is_trading_day(target) is False:
        target -= timedelta(days=1)
    return target.isoformat()


async def async_check_calendar_coverage(
    warn_days: int = 30,
    today_date: Optional[date] = None,
) -> Optional[str]:
    """Check remaining trading-calendar coverage and return a warning if < warn_days."""
    today = today_date or datetime.now(SHANGHAI_TZ).date()
    max_covered = LOCAL_CALENDAR_COVERAGE_END

    if (max_covered - today).days < warn_days:
        try:
            days = await asyncio.wait_for(
                asyncio.to_thread(_load_remote_trade_days),
                timeout=float(AKSHARE_CALL_TIMEOUT_SECONDS) + 5.0,
            )
            if days:
                max_covered = max(max_covered, max(days))
            else:
                return (
                    f"⚠️ 本地交易日历仅覆盖至 {LOCAL_CALENDAR_COVERAGE_END}，且在线日历获取失败；"
                    "超期后每日简报将保守跳过。"
                )
        except Exception as exc:
            return (
                f"⚠️ 本地交易日历仅覆盖至 {LOCAL_CALENDAR_COVERAGE_END}，且检查在线日历超时/失败 ({exc})。"
            )

    remaining = (max_covered - today).days
    if remaining < warn_days:
        return (
            f"⚠️ 交易日历覆盖预警：当前仅覆盖至 {max_covered.isoformat()}（剩余 {remaining} 天），"
            "跨年/超期后若上游未发布新日历，每日简报将保守跳过，请留意更新依赖。"
        )
    return None
