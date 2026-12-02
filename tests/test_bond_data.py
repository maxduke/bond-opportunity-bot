"""Unit tests for reinvested NAV reconstruction and EastMoney parsing."""

from __future__ import annotations

import json
from datetime import datetime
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
from src.database import add_whitelist, db_close, db_init, is_whitelisted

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

