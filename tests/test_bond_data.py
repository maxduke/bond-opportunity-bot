"""Unit tests for reinvested NAV reconstruction and EastMoney parsing."""

from __future__ import annotations

import asyncio
import json
from datetime import datetime
from threading import Event
from types import SimpleNamespace
from zoneinfo import ZoneInfo

import pytest
import requests

import src.bond_data as bond_data
from src.bond_data import (
    _parse_jbgk_meta,
    _parse_pingzhongdata,
    fetch_and_cache_fund,
    install_default_requests_timeout,
    reconstruct_nav_dataframe,
)
from src.database import add_whitelist, db_close, db_init, get_fetch_meta, is_whitelisted, set_fetch_meta

SHANGHAI_TZ = ZoneInfo("Asia/Shanghai")


def _ts_ms(year: int, month: int, day: int) -> int:
    return int(datetime(year, month, day, 0, 0, tzinfo=SHANGHAI_TZ).timestamp() * 1000)


def test_reconstruct_nav_handles_cash_dividend_and_split_fallback():
    # Day 1: unit=1.0000, acc=1.0000
    # Day 2: unit=1.0020, acc=1.0020 -> +0.20%
    # Day 3: dividend 0.0100 paid, unit=0.9930, acc=1.0030 -> exact return = (0.993+0.01)/1.002 - 1 = +0.0998%
    # Day 4: share split / AC anomaly where unit jumps but equityReturn is +0.05% -> falls back to equityReturn
    dw = [
        {"x": _ts_ms(2026, 1, 2), "y": 1.0000, "equityReturn": 0.0, "unitMoney": ""},
        {"x": _ts_ms(2026, 1, 5), "y": 1.0020, "equityReturn": 0.20, "unitMoney": ""},
        {"x": _ts_ms(2026, 1, 6), "y": 0.9930, "equityReturn": 0.10, "unitMoney": "分红：每10份派现金0.10元"},
        {"x": _ts_ms(2026, 1, 7), "y": 1.2000, "equityReturn": 0.05, "unitMoney": ""},
    ]
    ac = [
        [_ts_ms(2026, 1, 2), 1.0000],
        [_ts_ms(2026, 1, 5), 1.0020],
        [_ts_ms(2026, 1, 6), 1.0030],
        [_ts_ms(2026, 1, 7), 1.2100],
    ]
    df, stats = reconstruct_nav_dataframe("015736", dw, ac)
    assert len(df) == 4
    assert stats["div_count"] == 1
    assert stats["fallback_eq_count"] == 1
    expected_day3 = 1.0 * 1.002 * ((0.9930 + 0.0100) / 1.0020)
    assert abs(df.iloc[2]["reinvested_nav"] - expected_day3) < 1e-6
    expected_day4 = expected_day3 * 1.0005
    assert abs(df.iloc[3]["reinvested_nav"] - expected_day4) < 1e-6


def test_parse_pingzhongdata_and_jbgk():
    js = (
        'var fS_name = "长盛盛裕纯债D";'
        'var Data_assetAllocation = '
        + json.dumps(
            {
                "categories": ["2026-09-30"],
                "series": [
                    {"name": "股票占净比", "data": [0.0]},
                    {"name": "债券占净比", "data": [122.52]},
                    {"name": "现金占净比", "data": [0.34]},
                    {"name": "净资产", "data": [107.9]},
                ],
            }
        )
        + ";"
        + 'var Data_netWorthTrend = [{"x": 1700000000000, "y": 1.1, "equityReturn": 0.02, "unitMoney": ""}];'
        + "var Data_ACWorthTrend = [[1700000000000, 1.2]];"
    )
    parsed = _parse_pingzhongdata(js)
    assert parsed["name"] == "长盛盛裕纯债D"
    assert parsed["stock_pct"] == 0.0
    assert parsed["bond_pct"] == 122.52
    assert len(parsed["dw_list"]) == 1

    html = """
    <table>
      <tr><th>基金类型</th><td>债券型-长债</td><th>业绩比较基准</th><td>中债综合指数\n收益率</td></tr>
    </table>
    """
    ftype, bench = _parse_jbgk_meta(html)
    assert ftype == "债券型-长债"
    assert bench == "中债综合指数 收益率"


def test_atomic_fund_refresh_rolls_back_meta_on_nav_failure(tmp_path, monkeypatch):
    conn = db_init(tmp_path / "atomic_test.db", admin_user_id=1001)
    try:
        js = (
            'var fS_name = "测试纯债A";'
            'var Data_assetAllocation = {"categories": ["2026-09-30"], "series": [{"name": "股票占净比", "data": [0.0]}]};'
            'var Data_netWorthTrend = [{"x": 1700000000000, "y": 1.1, "equityReturn": 0.02, "unitMoney": ""}];'
            "var Data_ACWorthTrend = [[1700000000000, 1.2]];"
        )

        class FakeSess:
            headers = {}

            def get(self, url, timeout=15):
                return SimpleNamespace(text=js, ok=True, raise_for_status=lambda: None)

        def boom(*args, **kwargs):
            raise RuntimeError("reconstruct failed")

        monkeypatch.setattr(bond_data, "reconstruct_nav_dataframe", boom)

        with pytest.raises(RuntimeError, match="reconstruct failed"):
            fetch_and_cache_fund(conn, "015736", session=FakeSess(), refresh=True)

        # Subsequent unrelated whitelist commit must NOT persist partial fund_meta
        add_whitelist(2002, conn=conn)
        assert is_whitelisted(2002, conn=conn)
        assert conn.execute("SELECT * FROM fund_meta WHERE code='015736'").fetchone() is None
    finally:
        db_close()


def test_default_requests_timeout_is_injected(monkeypatch):
    captured = {}

    def fake_orig(self, method, url, *args, **kwargs):
        captured["timeout"] = kwargs.get("timeout")
        return SimpleNamespace(status_code=200)

    monkeypatch.setattr(bond_data, "_ORIG_SESSION_REQUEST", fake_orig)
    monkeypatch.setattr(bond_data, "_TIMEOUT_PATCHED", False)
    install_default_requests_timeout(25.0)
    sess = requests.Session()
    sess.request("GET", "https://example.com")
    assert captured["timeout"] == (10.0, 25.0)


def test_ensure_macro_fresh_degrades_when_repo_fails_with_recent_cache(tmp_path, monkeypatch):
    import pandas as pd
    from src.formatters import format_macro_overview
    from src.scoring import extract_macro_overview, prepare_macro_features

    conn = db_init(tmp_path / "repo_degrade.db", admin_user_id=1001)
    try:
        # Seed >= 750 days of ChinaBond Treasury yields so incremental path runs
        b_dates = pd.bdate_range("2023-01-02", periods=760)
        rows = [
            ("中债国债收益率曲线", d.strftime("%Y-%m-%d"), 1.2, 1.25, 1.3, 1.4, 1.5, 1.6, 1.7, 2.1)
            for d in b_dates[:-1]
        ]
        conn.executemany("INSERT INTO bond_yields VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)", rows)
        conn.commit()

        last_dt = b_dates[-1].strftime("%Y-%m-%d")
        prev_dt = b_dates[-2].strftime("%Y-%m-%d")

        def fake_yield(start_date, end_date):
            return pd.DataFrame(
                [
                    {
                        "曲线名称": "中债国债收益率曲线",
                        "日期": last_dt,
                        "3月": 1.2,
                        "6月": 1.25,
                        "1年": 1.3,
                        "3年": 1.4,
                        "5年": 1.5,
                        "7年": 1.6,
                        "10年": 1.7,
                        "30年": 2.1,
                    },
                    {
                        "曲线名称": "中债中短期票据收益率曲线(AAA)",
                        "日期": last_dt,
                        "3月": 1.4,
                        "6月": 1.45,
                        "1年": 1.5,
                        "3年": 1.85,
                        "5年": 1.95,
                        "7年": 2.0,
                        "10年": 2.1,
                        "30年": None,
                    },
                ]
            )

        def failing_repo(start_date, end_date):
            raise TimeoutError("chinamoney timeout")

        monkeypatch.setattr(bond_data.ak, "bond_china_yield", fake_yield)
        monkeypatch.setattr(bond_data.ak, "interest_rate_repo_hist_cm", failing_repo)
        monkeypatch.setattr(bond_data, "FETCH_RETRY_DELAY_SECONDS", 0.0)

        # Case 1: Empty repo_rates -> cannot degrade, must raise
        with pytest.raises(TimeoutError):
            bond_data.ensure_macro_fresh(conn, ttl_hours=0.0)

        # Case 2: Recent repo_rates cached (<= 7 days behind latest yield date) -> degrades cleanly
        for d in b_dates[-25:-1]:
            conn.execute(
                "INSERT INTO repo_rates VALUES (?, ?, ?, ?, ?, ?, ?)",
                (d.strftime("%Y-%m-%d"), 1.3, 1.4, 1.42, 1.28, 1.38, 1.40),
            )
        conn.commit()

        info = bond_data.ensure_macro_fresh(conn, ttl_hours=0.0)
        assert info["repo_degraded"] is True
        assert info["repo_max_date"] == prev_dt

        wide = bond_data.load_yield_wide(conn)
        macro_df = prepare_macro_features(wide)
        ov = extract_macro_overview(macro_df)
        assert ov is not None
        assert ov.date == last_dt
        assert ov.repo_date == prev_dt
        rendered = format_macro_overview(ov)
        assert f"缓存 {prev_dt}" in rendered

        set_fetch_meta("macro_refreshed_at", datetime.now(SHANGHAI_TZ).isoformat(), conn=conn)
        # Today's curve exists, so only checking its date would take the TTL fast path.
        monkeypatch.setattr(bond_data.ak, "interest_rate_repo_hist_cm", lambda **_: pd.DataFrame())
        info = bond_data.ensure_macro_fresh(conn, required_date=last_dt)
        assert info["repo_max_date"] == prev_dt and info["repo_degraded"]
        assert not info["refreshed"]
        assert get_fetch_meta("macro_refreshed_at", conn=conn) is None
    finally:
        db_close()


def test_refresh_timeout_keeps_the_worker_serialized():
    started = Event()
    release = Event()
    order = []

    def refresh_first():
        started.set()
        release.wait(3)
        order.append("first")
        return {}

    def refresh_second():
        order.append("second")
        return {}

    async def run():
        lock = asyncio.Lock()
        first = asyncio.create_task(bond_data._run_refresh(lock, 0.2, refresh_first))
        try:
            assert await asyncio.to_thread(started.wait, 1)
            with pytest.raises(TimeoutError):
                await first
            assert lock.locked()
            second = asyncio.create_task(bond_data._run_refresh(lock, 1.0, refresh_second))
            await asyncio.sleep(0)
        finally:
            release.set()
        await second
        assert order == ["first", "second"]

    asyncio.run(run())


def test_cold_start_backfill_raises_on_upstream_failure(tmp_path, monkeypatch):
    conn = db_init(tmp_path / "cold_start_fail.db", admin_user_id=1001)
    try:
        monkeypatch.setattr(bond_data, "FETCH_RETRY_DELAY_SECONDS", 0.0)
        monkeypatch.setattr(
            bond_data.ak,
            "bond_china_yield",
            lambda **_: (_ for _ in ()).throw(TimeoutError("chinabond down")),
        )
        with pytest.raises(TimeoutError, match="chinabond down"):
            bond_data.ensure_macro_fresh(conn, ttl_hours=6.0, backfill_years=1)
    finally:
        db_close()


def test_jbgk_retries_and_incomplete_qualification_bypasses_ttl_cache(tmp_path, monkeypatch):
    conn = db_init(tmp_path / "jbgk_retry.db", admin_user_id=1001)
    try:
        monkeypatch.setattr(bond_data, "FETCH_RETRY_DELAY_SECONDS", 0.0)
        dates = [datetime(2026, 1, d + 1, 0, 0, tzinfo=SHANGHAI_TZ) for d in range(15)]
        dw = [
            {"x": int(dt.timestamp() * 1000), "y": round(1.0 + i * 0.001, 4), "equityReturn": 0.1, "unitMoney": ""}
            for i, dt in enumerate(dates)
        ]
        ac = [[int(dt.timestamp() * 1000), round(1.0 + i * 0.001, 4)] for i, dt in enumerate(dates)]
        pz_js = (
            'var fS_name = "测试纯债A";'
            'var Data_assetAllocation = {"categories": ["2026-09-30"], "series": [{"name": "股票占净比", "data": [0.0]}]};'
            f"var Data_netWorthTrend = {json.dumps(dw)};"
            f"var Data_ACWorthTrend = {json.dumps(ac)};"
        )
        jbgk_html = '<table><tr><th>基金类型</th><td>债券型-长债</td><th>业绩比较基准</th><td>中债综合指数</td></tr></table>'

        jbgk_calls = 0

        class RetrySess:
            headers = {}

            def get(self, url, timeout=15):
                nonlocal jbgk_calls
                if "pingzhongdata" in url:
                    return SimpleNamespace(text=pz_js, ok=True, raise_for_status=lambda: None)
                jbgk_calls += 1
                if jbgk_calls == 1:
                    raise TimeoutError("jbgk temporary timeout")
                return SimpleNamespace(text=jbgk_html, ok=True, raise_for_status=lambda: None)

        info1 = fetch_and_cache_fund(conn, "015736", session=RetrySess(), ttl_hours=6.0)
        assert jbgk_calls == 2
        assert info1["cached"] is False
        meta1 = bond_data.load_fund_meta_row(conn, "015736")
        assert meta1 is not None and meta1["fund_type"] == "债券型-长债"

        # If fund_type is cleared in DB, TTL fast-path must NOT short-circuit
        conn.execute("UPDATE fund_meta SET fund_type = NULL WHERE code = '015736'")
        conn.commit()
        info2 = fetch_and_cache_fund(conn, "015736", session=RetrySess(), ttl_hours=6.0)
        assert info2["cached"] is False
        meta2 = bond_data.load_fund_meta_row(conn, "015736")
        assert meta2 is not None and meta2["fund_type"] == "债券型-长债"

        # A missing allocation needs a retry even with fresh NAV and type.
        conn.execute("UPDATE fund_meta SET stock_pct = NULL WHERE code = '015736'")
        conn.commit()
        retry = fetch_and_cache_fund(conn, "015736", session=RetrySess(), ttl_hours=6.0)
        assert retry["cached"] is False
        assert bond_data.load_fund_meta_row(conn, "015736")["stock_pct"] == 0.0

        # A disclosed zero is valid and cacheable.
        info3 = fetch_and_cache_fund(conn, "015736", session=RetrySess(), ttl_hours=6.0)
        assert info3["cached"] is True
    finally:
        db_close()
