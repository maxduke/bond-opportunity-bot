"""Unit tests for reinvested NAV reconstruction and EastMoney parsing."""

from __future__ import annotations

import json
from datetime import datetime
from zoneinfo import ZoneInfo

from src.bond_data import _parse_jbgk_meta, _parse_pingzhongdata, reconstruct_nav_dataframe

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
