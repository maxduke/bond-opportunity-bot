"""Unit tests for the extended XSHG trading calendar."""

from __future__ import annotations

import asyncio
from datetime import date, datetime, timedelta
from zoneinfo import ZoneInfo

import pandas as pd

from src import market

SHANGHAI_TZ = ZoneInfo("Asia/Shanghai")

_OFFICIAL_2027_WEEKDAY_HOLIDAYS = (
    date(2027, 1, 1),
    date(2027, 2, 5),
    date(2027, 2, 8),
    date(2027, 2, 9),
    date(2027, 2, 10),
    date(2027, 2, 11),
    date(2027, 2, 12),
    date(2027, 4, 5),
    date(2027, 5, 3),
    date(2027, 5, 4),
    date(2027, 5, 5),
    date(2027, 6, 9),
    date(2027, 9, 15),
    date(2027, 10, 1),
    date(2027, 10, 4),
    date(2027, 10, 5),
    date(2027, 10, 6),
    date(2027, 10, 7),
)


def test_local_calendar_covers_full_2027():
    assert market.LOCAL_CALENDAR_COVERAGE_END >= date(2027, 12, 31)

    for holiday in _OFFICIAL_2027_WEEKDAY_HOLIDAYS:
        assert market.is_trading_day(holiday) is False
        assert asyncio.run(market.async_is_trading_day(holiday)) is False

    for trading_day in (
        date(2027, 1, 4),
        date(2027, 2, 4),
        date(2027, 2, 15),
        date(2027, 10, 8),
        date(2027, 12, 31),
    ):
        assert market.is_trading_day(trading_day) is True
        assert asyncio.run(market.async_is_trading_day(trading_day)) is True

    # Makeup weekend workdays remain closed for SSE/SZSE.
    for weekend in (
        date(2027, 1, 31),
        date(2027, 2, 14),
        date(2027, 5, 8),
        date(2027, 9, 26),
        date(2027, 10, 9),
    ):
        assert market.is_trading_day(weekend) is False

    day = date(2027, 1, 1)
    trading_count = 0
    while day.year == 2027:
        if market.is_trading_day(day):
            trading_count += 1
        day += timedelta(days=1)
    assert trading_count == 243


def test_extended_calendar_schedule_excludes_2027_holidays():
    sched_holiday = market.CHINA_CALENDAR.schedule("2027-01-01", "2027-01-01")
    sched_open = market.CHINA_CALENDAR.schedule("2027-01-04", "2027-01-04")
    assert sched_holiday.empty
    assert not sched_open.empty


def test_extended_calendar_yields_when_upstream_covers_2027():
    class _FakeBaseCalendar:
        regular_holidays = None
        weekmask = "Mon Tue Wed Thu Fri"
        adhoc_holidays = pd.DatetimeIndex(["2027-01-01", "2027-01-04"])

        def holidays(self):
            return self.adhoc_holidays

        def valid_days(self, start_date, end_date, tz="UTC"):
            return pd.DatetimeIndex([pd.Timestamp("2027-01-05", tz=tz)])

        def schedule(self, start_date, end_date, *args, **kwargs):
            return pd.DataFrame(index=pd.DatetimeIndex(["2027-01-05"]))

    wrapped = market._ExtendedXSHGCalendar(_FakeBaseCalendar(), market._SUPPLEMENTAL_XSHG_HOLIDAYS)
    assert wrapped._custom_bday is None
    assert list(wrapped.adhoc_holidays) == [pd.Timestamp("2027-01-01"), pd.Timestamp("2027-01-04")]


def test_expected_scoring_date_skips_2027_new_year():
    dt = datetime(2027, 1, 1, 18, 0, tzinfo=SHANGHAI_TZ)
    assert asyncio.run(market.expected_scoring_date(dt)) == "2026-12-31"


def test_calendar_coverage_check_no_warning_for_2026_12_25():
    warn = asyncio.run(market.async_check_calendar_coverage(warn_days=30, today_date=date(2026, 12, 25)))
    assert warn is None
