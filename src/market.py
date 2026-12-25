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

# Official SSE/SZSE weekday closures beyond upstream calendar coverage (上证函〔2026〕4229号).
# Weekends are already excluded by the XSHG weekmask ("Mon Tue Wed Thu Fri").
_SUPPLEMENTAL_XSHG_HOLIDAYS = (
    # 2027 元旦 (Jan 1 Fri - Jan 3 Sun)
    "2027-01-01",
    # 2027 春节 (Feb 5 Fri - Feb 13 Sat)
    "2027-02-05", "2027-02-08", "2027-02-09", "2027-02-10", "2027-02-11", "2027-02-12",
    # 2027 清明节 (Apr 3 Sat - Apr 5 Mon)
    "2027-04-05",
    # 2027 劳动节 (May 1 Sat - May 5 Wed)
    "2027-05-03", "2027-05-04", "2027-05-05",
    # 2027 端午节 (Jun 9 Wed)
    "2027-06-09",
    # 2027 中秋节 (Sep 15 Wed)
    "2027-09-15",
    # 2027 国庆节 (Oct 1 Fri - Oct 7 Thu)
    "2027-10-01", "2027-10-04", "2027-10-05", "2027-10-06", "2027-10-07",
)


class _ExtendedXSHGCalendar:
    """Wrap XSHG calendar with supplemental holidays for years past upstream coverage."""

    def __init__(self, base_calendar, supplemental_holidays):
        self._base = base_calendar
        base_holidays = pd.DatetimeIndex(base_calendar.adhoc_holidays)
        base_max_year = int(base_holidays.max().year) if len(base_holidays) else 0
        extra_dates = [
            ts for ts in (pd.Timestamp(d) for d in supplemental_holidays)
            if ts.year > base_max_year
        ]
        if extra_dates:
            self._adhoc_holidays = base_holidays.union(pd.DatetimeIndex(extra_dates)).sort_values()
            self._custom_bday = pd.tseries.offsets.CustomBusinessDay(
                holidays=self._adhoc_holidays,
                calendar=base_calendar.regular_holidays,
                weekmask=base_calendar.weekmask,
            )
        else:
            self._adhoc_holidays = base_holidays
            self._custom_bday = None

    @property
    def adhoc_holidays(self) -> pd.DatetimeIndex:
        return self._adhoc_holidays

    def holidays(self):
        return self._custom_bday if self._custom_bday is not None else self._base.holidays()

    def valid_days(self, start_date, end_date, tz="UTC") -> pd.DatetimeIndex:
        if self._custom_bday is None:
            return self._base.valid_days(start_date=start_date, end_date=end_date, tz=tz)
        return pd.date_range(start_date, end_date, freq=self._custom_bday, normalize=True, tz=tz)

    def schedule(self, start_date, end_date, *args, **kwargs) -> pd.DataFrame:
        sched = self._base.schedule(start_date=start_date, end_date=end_date, *args, **kwargs)
        if self._custom_bday is None or sched.empty:
            return sched
        holiday_dates = set(self._adhoc_holidays.normalize().date)
        return sched.loc[[d.date() not in holiday_dates for d in sched.index]]

    def __getattr__(self, name):
        return getattr(self._base, name)


CHINA_CALENDAR = _ExtendedXSHGCalendar(mcal.get_calendar("XSHG"), _SUPPLEMENTAL_XSHG_HOLIDAYS)
_LOCAL_HOLIDAYS = CHINA_CALENDAR.adhoc_holidays
LOCAL_CALENDAR_COVERAGE_START = _LOCAL_HOLIDAYS.min().date()
# XSHG precomputes holidays by calendar year, including sessions after the last holiday.
LOCAL_CALENDAR_COVERAGE_END = date(_LOCAL_HOLIDAYS.max().year, 12, 31)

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
        days = CHINA_CALENDAR.valid_days(start_date=target.isoformat(), end_date=target.isoformat())
        return not days.empty
    return _classify_with_remote(target, _load_remote_trade_days())


async def async_is_trading_day(check_date: Optional[date | datetime] = None) -> Optional[bool]:
    """Non-blocking trading-day check offloading Sina calendar requests off the event loop."""
    target = _to_shanghai_date(check_date)
    if target.weekday() >= 5:
        return False
    if LOCAL_CALENDAR_COVERAGE_START <= target <= LOCAL_CALENDAR_COVERAGE_END:
        days = CHINA_CALENDAR.valid_days(start_date=target.isoformat(), end_date=target.isoformat())
        return not days.empty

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
