"""Chinese bond/equity trading calendar helper."""

from __future__ import annotations

import json
import logging
from datetime import date, datetime
from typing import Optional
from zoneinfo import ZoneInfo

import akshare as ak
import pandas as pd
import pandas_market_calendars as mcal

logger = logging.getLogger(__name__)
SHANGHAI_TZ = ZoneInfo("Asia/Shanghai")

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
    try:
        df = ak.tool_trade_date_hist_sina()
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


def is_trading_day(check_date: Optional[date | datetime] = None) -> Optional[bool]:
    """Return True/False if `check_date` is a China trading day, or None if unverified."""
    target = _to_shanghai_date(check_date)
    if target.weekday() >= 5:
        return False

    if LOCAL_CALENDAR_COVERAGE_START <= target <= LOCAL_CALENDAR_COVERAGE_END:
        sched = CHINA_CALENDAR.schedule(start_date=target.isoformat(), end_date=target.isoformat())
        return not sched.empty

    days = _load_remote_trade_days()
    if not days:
        return None
    if min(days) <= target <= max(days):
        return target in days
    return None
