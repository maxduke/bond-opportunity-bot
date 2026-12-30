"""Deterministic unit tests for the frozen V2 bond scoring engine."""

from __future__ import annotations

import json
import numpy as np
import pandas as pd

from src.scoring import (
    QUAL_EQUITY_HYBRID,
    QUAL_PURE_BOND,
    QUAL_UNVERIFIED,
    classify_fund_qualification,
    compute_scored_panel,
    evaluate_latest_snapshot,
    extract_macro_overview,
    is_opportunity_eligible,
    lin_score,
    prepare_macro_features,
    rolling_percentile,
)


def _make_synthetic_macro(n_days: int = 820) -> pd.DataFrame:
    dates = pd.bdate_range("2023-01-02", periods=n_days)
    # Mild oscillation around 2.0%..2.6%
    t = np.linspace(0, 6 * np.pi, n_days)
    y5 = 2.20 + 0.30 * np.sin(t)
    y3 = y5 - 0.15
    y1 = y5 - 0.35
    y10 = y5 + 0.25
    y30 = y10 + 0.35
    mtn_y3 = y3 + 0.45
    mtn_y5 = y5 + 0.50
    fdr007 = np.full(n_days, 1.70)
    return pd.DataFrame(
        {
            "date": dates,
            "tsy_y1": y1,
            "tsy_y3": y3,
            "tsy_y5": y5,
            "tsy_y10": y10,
            "tsy_y30": y30,
            "mtn_y3": mtn_y3,
            "mtn_y5": mtn_y5,
            "fdr007": fdr007,
            "fr007": fdr007 + 0.05,
        }
    )


def _make_nav(dates: pd.DatetimeIndex, daily_ret: float = 0.00015) -> pd.DataFrame:
    nav = np.cumprod(np.full(len(dates), 1.0 + daily_ret))
    return pd.DataFrame(
        {
            "date": dates,
            "unit_nav": nav,
            "acc_nav": nav,
            "equity_return_pct": np.full(len(dates), daily_ret * 100.0),
            "reinvested_nav": nav,
            "unit_money": [""] * len(dates),
        }
    )


def test_lin_score_clamping():
    s = pd.Series([-100.0, -15.0, 30.0, 75.0, 200.0])
    out = lin_score(s, -15.0, 75.0, 20.0)
    assert out.tolist() == [0.0, 0.0, 10.0, 20.0, 20.0]


def test_rolling_percentile_is_strictly_causal():
    s1 = pd.Series([1.0, 2.0, 3.0, 4.0, 5.0, 2.5, 1.5])
    s2 = pd.Series([1.0, 2.0, 3.0, 4.0, 5.0, 2.5, 999.0])
    p1 = rolling_percentile(s1, window=10, min_periods=3)
    p2 = rolling_percentile(s2, window=10, min_periods=3)
    assert p1.iloc[:6].equals(p2.iloc[:6])


def test_strong_opportunity_and_anti_knife_cap():
    wide = _make_synthetic_macro(820)
    # Set final 30 days to high yield, wide credit spread, positive carry
    wide.loc[wide.index[-30:], "tsy_y5"] = 2.85
    wide.loc[wide.index[-30:], "tsy_y3"] = 2.60
    wide.loc[wide.index[-30:], "mtn_y3"] = 3.30  # 70 bps credit spread
    wide.loc[wide.index[-30:], "fdr007"] = 1.60  # +125 bps carry
    # Case A: stable recent 20d yields (no yield surge) -> uncapped STRONG/RARE
    macro_a = prepare_macro_features(wide)
    nav_df = _make_nav(wide["date"])
    snap_a = evaluate_latest_snapshot("015736", "长盛盛裕纯债D", "mid_long_credit", nav_df, macro_a)
    assert snap_a.score >= 75.0
    assert snap_a.knife_capped is False
    assert snap_a.effective_level in ("STRONG", "RARE")

    # Case B: sudden +40bps jump in last 10 days + falling 5d NAV -> anti-knife cap triggers
    wide_b = wide.copy()
    wide_b.loc[wide_b.index[-30:-10], "tsy_y5"] = 2.40
    wide_b.loc[wide_b.index[-10:], "tsy_y5"] = 2.85
    macro_b = prepare_macro_features(wide_b)
    nav_b = nav_df.copy()
    nav_b.loc[nav_b.index[-5:], "reinvested_nav"] *= np.array([0.999, 0.998, 0.997, 0.996, 0.995])
    snap_b = evaluate_latest_snapshot("015736", "长盛盛裕纯债D", "mid_long_credit", nav_b, macro_b)
    assert snap_b.raw_level in ("STRONG", "RARE")
    assert snap_b.knife_capped is True
    assert snap_b.risk_flag and "防接飞刀" in snap_b.risk_reasons
    assert not snap_b.eligible(45)
    assert snap_b.effective_level == "MODERATE"


def test_tactical_risk_warning_triggers():
    wide = _make_synthetic_macro(820)
    # Force overheat + negative carry + tight credit spread on last day
    wide.loc[wide.index[-60:-10], "tsy_y5"] = 2.20
    wide.loc[wide.index[-10:], "tsy_y5"] = 1.75  # far below MA60 & 3Y pct ~ 0%
    wide.loc[wide.index[-10:], "fdr007"] = 1.90  # negative carry (-15 bps)
    wide.loc[wide.index[-10:], "tsy_y3"] = 1.60
    wide.loc[wide.index[-10:], "mtn_y3"] = 1.80  # 20 bps tight credit spread
    macro_df = prepare_macro_features(wide)

    nav_df = _make_nav(wide["date"], daily_ret=0.0001)
    # Steady rally pushes RSI14 above 70
    for idx in range(len(nav_df) - 20, len(nav_df)):
        nav_df.loc[idx, "reinvested_nav"] = nav_df.loc[idx - 1, "reinvested_nav"] * 1.001

    snap = evaluate_latest_snapshot(
        "110008",
        "易方达稳健收益债券B",
        "mid_long_credit",
        nav_df,
        macro_df,
        stock_pct=17.1,
    )
    assert snap.risk_flag is True
    assert "利率急下过热" in snap.risk_reasons
    assert "低估负Carry追高" in snap.risk_reasons
    assert "信用利差极度压缩" in snap.risk_reasons
    assert snap.equity_warning is not None
    assert "17.1%" in snap.equity_warning


def test_delta_attribution_and_macro_overview():
    wide = _make_synthetic_macro(820)
    macro_df = prepare_macro_features(wide)
    nav_df = _make_nav(wide["date"])

    snap1 = evaluate_latest_snapshot("007097", "汇添富1-3年国开债A", "rate_1_3y", nav_df, macro_df)
    prev_row = {"score": snap1.score - 2.5, "breakdown_json": json.dumps(snap1.to_breakdown_dict())}
    snap2 = evaluate_latest_snapshot(
        "007097", "汇添富1-3年国开债A", "rate_1_3y", nav_df, macro_df, prev_snapshot=prev_row
    )
    assert snap2.score_delta == 2.5
    assert snap2.factor_deltas is not None
    assert snap2.factor_deltas["yield_3y_score"] == 0.0

    overview = extract_macro_overview(macro_df)
    assert overview is not None
    assert overview.tsy_y10 is not None
    assert overview.credit_3y_bps is not None
    assert overview.fdr007_ma20 is not None


def test_unified_eligibility_and_three_state_qualification():
    assert classify_fund_qualification(0.0, True) == (QUAL_PURE_BOND, None)
    q_eq, w_eq = classify_fund_qualification(18.0, True)
    assert q_eq == QUAL_EQUITY_HYBRID and "18.0%" in w_eq
    q_unv, w_unv = classify_fund_qualification(None, None)
    assert q_unv == QUAL_UNVERIFIED and "待确认" in w_unv
    q_pre, _ = classify_fund_qualification(None, False)
    assert q_pre == QUAL_EQUITY_HYBRID
    assert classify_fund_qualification(0.0, fund_type="FOF-均衡型")[0] == QUAL_EQUITY_HYBRID
    assert classify_fund_qualification(0.0)[0] == QUAL_UNVERIFIED
    assert classify_fund_qualification(0.0, True, fund_type="债券型-混合一级")[0] == QUAL_PURE_BOND

    # Score 100 capped to MODERATE must NOT pass min_score=75 (requires STRONG)
    assert is_opportunity_eligible(100.0, "MODERATE", 75.0, QUAL_PURE_BOND, is_stale=False) is False
    # Score 78 STRONG passes 75 only when pure_bond & fresh
    assert is_opportunity_eligible(78.0, "STRONG", 75.0, QUAL_PURE_BOND, is_stale=False) is True
    assert is_opportunity_eligible(78.0, "STRONG", 75.0, QUAL_PURE_BOND, is_stale=True) is False
    assert is_opportunity_eligible(78.0, "STRONG", 75.0, QUAL_EQUITY_HYBRID, is_stale=False) is False
    assert is_opportunity_eligible(78.0, "STRONG", 75.0, QUAL_UNVERIFIED, is_stale=False) is False


def test_evaluate_latest_snapshot_marks_stale_expected_date():
    wide = _make_synthetic_macro(820)
    macro_df = prepare_macro_features(wide)
    nav_df = _make_nav(wide["date"])
    last_dt = wide["date"].iloc[-1].strftime("%Y-%m-%d")
    future_dt = (wide["date"].iloc[-1] + pd.Timedelta(days=1)).strftime("%Y-%m-%d")

    fresh_snap = evaluate_latest_snapshot(
        "015736", "长盛盛裕纯债D", "mid_long_credit", nav_df, macro_df,
        stock_pct=0.0, expected_date=last_dt, fund_type="债券型-长债",
    )
    assert fresh_snap.is_stale is False
    assert fresh_snap.qualification == QUAL_PURE_BOND

    stale_snap = evaluate_latest_snapshot(
        "015736", "长盛盛裕纯债D", "mid_long_credit", nav_df, macro_df,
        stock_pct=0.0, expected_date=future_dt,
    )
    assert stale_snap.is_stale is True
    assert len(stale_snap.stale_reasons) == 2


def test_macro_actual_dates_and_repo_expiry():
    wide = _make_synthetic_macro()
    today = wide["date"].iloc[-1]
    nav = _make_nav(wide["date"])
    wide.loc[wide.index[-1], ["tsy_y5", "mtn_y3", "fdr007"]] = np.nan
    incomplete = prepare_macro_features(wide)
    overview = extract_macro_overview(incomplete)
    assert overview.tsy_y5 is None and overview.credit_3y_bps is None
    short_gap = evaluate_latest_snapshot(
        "015736", "基金", "mid_long_credit", nav, incomplete,
        expected_date=today.date().isoformat(),
    )
    assert short_gap.nav_date == today.date().isoformat()
    assert short_gap.macro_date == wide["date"].iloc[-2].date().isoformat()
    assert short_gap.is_stale

    # Recent repo carry is allowed, but an old moving average cannot replace missing fixings.
    wide.loc[wide.index[-1], ["tsy_y5", "mtn_y3"]] = wide.loc[
        wide.index[-2], ["tsy_y5", "mtn_y3"]
    ].to_numpy()
    short_repo = evaluate_latest_snapshot(
        "015736", "基金", "mid_long_credit", nav, prepare_macro_features(wide),
        expected_date=today.date().isoformat(),
    )
    assert not short_repo.is_stale

    wide.loc[wide.index[-10:], "fdr007"] = np.nan
    long_gap = evaluate_latest_snapshot(
        "015736", "基金", "mid_long_credit", nav, prepare_macro_features(wide),
        expected_date=today.date().isoformat(),
    )
    assert long_gap.nav_date < today.date().isoformat()
    assert any("FDR007" in reason for reason in long_gap.stale_reasons)


def test_late_nav_does_not_falsely_mark_macro_stale():
    wide = _make_synthetic_macro()
    macro_df = prepare_macro_features(wide)
    today = wide["date"].iloc[-1].strftime("%Y-%m-%d")
    yesterday = wide["date"].iloc[-2].strftime("%Y-%m-%d")
    nav_late = _make_nav(wide["date"].iloc[:-1])

    snap = evaluate_latest_snapshot(
        "015736", "长盛盛裕纯债D", "mid_long_credit", nav_late, macro_df,
        stock_pct=0.0, expected_date=today, fund_type="债券型-长债",
    )
    assert snap.nav_date == yesterday
    assert snap.is_stale is True
    assert len(snap.stale_reasons) == 1
    assert "基金净值" in snap.stale_reasons[0]
    assert "中债" not in snap.stale_reasons[0]


def test_score_delta_falls_back_to_prev_trading_day_on_same_day_snapshot():
    wide = _make_synthetic_macro()
    wide.loc[wide.index[-1], "tsy_y5"] = wide.loc[wide.index[-2], "tsy_y5"] + 0.30
    macro_df = prepare_macro_features(wide)
    nav_df = _make_nav(wide["date"])

    base_snap = evaluate_latest_snapshot("015736", "长盛盛裕纯债D", "mid_long_credit", nav_df, macro_df)
    same_day_prev = {
        "nav_date": base_snap.nav_date,
        "score": base_snap.score,
        "breakdown_json": json.dumps(base_snap.to_breakdown_dict()),
    }
    snap = evaluate_latest_snapshot(
        "015736", "长盛盛裕纯债D", "mid_long_credit", nav_df, macro_df, prev_snapshot=same_day_prev
    )
    assert snap.score_delta is not None
    assert snap.score_delta > 0.0
    assert snap.factor_deltas is not None


def test_today_nav_with_missing_fdr007_ma20_diagnoses_missing_input_not_late_nav():
    wide = _make_synthetic_macro()
    today_dt = wide["date"].iloc[-1]
    yesterday_dt = wide["date"].iloc[-2]
    today_str = today_dt.strftime("%Y-%m-%d")
    yesterday_str = yesterday_dt.strftime("%Y-%m-%d")
    # Blank prior 15 days of FDR007 so today has an FDR007 obs, but fdr007_ma20 rolling(20, min_periods=10) is NaN on today
    wide.loc[wide.index[-20:-5], "fdr007"] = np.nan
    wide.loc[wide.index[-5:-1], "fdr007"] = np.nan
    macro_df = prepare_macro_features(wide)
    nav_df = _make_nav(wide["date"])

    snap = evaluate_latest_snapshot(
        "015736", "长盛盛裕纯债D", "mid_long_credit", nav_df, macro_df,
        stock_pct=0.0, expected_date=today_str, fund_type="债券型-长债",
    )
    assert snap.is_stale is True
    assert snap.nav_date < today_str
    assert snap.score_delta is None
    assert not any("基金净值仍停留在" in r for r in snap.stale_reasons)
    assert any("缺少评分输入" in r and "FDR007" in r for r in snap.stale_reasons)
    assert not any(yesterday_str == today_str for _ in [1])


def test_score_delta_consistent_with_10_day_old_snapshot_and_repeat_check():
    wide = _make_synthetic_macro()
    wide.loc[wide.index[-1], "tsy_y5"] = wide.loc[wide.index[-2], "tsy_y5"] + 0.25
    macro_df = prepare_macro_features(wide)
    nav_df = _make_nav(wide["date"])

    old_snap = {
        "nav_date": wide["date"].iloc[-11].strftime("%Y-%m-%d"),
        "score": 10.0,
        "breakdown_json": json.dumps({"yield_3y_score": 0.0}),
    }
    first = evaluate_latest_snapshot(
        "015736", "长盛盛裕纯债D", "mid_long_credit", nav_df, macro_df, prev_snapshot=old_snap
    )
    same_day_snap = {
        "nav_date": first.nav_date,
        "score": first.score,
        "breakdown_json": json.dumps(first.to_breakdown_dict()),
    }
    second = evaluate_latest_snapshot(
        "015736", "长盛盛裕纯债D", "mid_long_credit", nav_df, macro_df, prev_snapshot=same_day_snap
    )
    assert first.score_delta is not None
    assert first.score_delta == second.score_delta
    assert first.factor_deltas == second.factor_deltas


def test_spring_festival_11_day_repo_gap_does_not_expire_but_14_day_gap_does():
    wide = _make_synthetic_macro()
    # Replace final two dates with a Spring Festival-like 11-calendar-day jump (2027-02-04 -> 2027-02-15)
    base_dates = pd.bdate_range("2023-12-01", periods=len(wide) - 1, freq="B")
    # Ensure last base date is 2027-02-04 by shifting
    end_shift = pd.Timestamp("2027-02-04") - base_dates[-1]
    dates_pre = base_dates + end_shift
    post_holiday = pd.Timestamp("2027-02-15")
    wide["date"] = list(dates_pre) + [post_holiday]
    # Simulate FDR007 not yet published on first trading day after Spring Festival (11-day gap)
    wide.loc[wide.index[-1], "fdr007"] = np.nan
    macro_11d = prepare_macro_features(wide)
    nav_df = _make_nav(wide["date"])

    snap_11d = evaluate_latest_snapshot(
        "015736", "长盛盛裕纯债D", "mid_long_credit", nav_df, macro_11d,
        stock_pct=0.0, expected_date="2027-02-15", fund_type="债券型-长债",
    )
    assert snap_11d.nav_date == "2027-02-15"
    assert snap_11d.is_stale is False

    # A 14-calendar-day gap (2027-02-04 -> 2027-02-18) must still expire
    wide_14d = wide.copy()
    wide_14d.loc[wide_14d.index[-1], "date"] = pd.Timestamp("2027-02-18")
    nav_14d = _make_nav(wide_14d["date"])
    snap_14d = evaluate_latest_snapshot(
        "015736", "长盛盛裕纯债D", "mid_long_credit", nav_14d, prepare_macro_features(wide_14d),
        stock_pct=0.0, expected_date="2027-02-18", fund_type="债券型-长债",
    )
    assert snap_14d.is_stale is True
    assert any("FDR007" in reason for reason in snap_14d.stale_reasons)


