#!/usr/bin/env python3
"""Point-in-time empirical validation for frozen V2 bond scoring & non-DCA allocation."""

from __future__ import annotations

import argparse
import math
import sqlite3
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.bond_data import (  # noqa: E402
    DEFAULT_DB_PATH,
    USER_FUNDS,
    ensure_research_dataset,
    load_all_fund_meta,
    load_fund_nav,
    load_yield_wide,
)
from src.presets import get_bucket_meta  # noqa: E402
from src.scoring import (  # noqa: E402
    LEVELS,
    QUAL_PURE_BOND,
    compute_scored_panel,
    is_opportunity_eligible,
    prepare_macro_features,
    rolling_percentile,
    wilder_rsi,
)

EVAL_START = "2019-01-01"


@dataclass(frozen=True)
class FundSpec:
    code: str
    bucket: str
    spread_type: str  # "credit_3y" | "credit_5y" | "term_10_1"
    is_pure_bond: bool = True
    proxy_for: Optional[str] = None


FUND_SPECS: tuple[FundSpec, ...] = (
    FundSpec("004155", "short_credit", "credit_3y", True),
    FundSpec("007194", "short_credit", "credit_3y", True),
    FundSpec("007097", "rate_1_3y", "term_10_1", True),
    FundSpec("006484", "rate_1_3y", "term_10_1", True),
    FundSpec("001235", "mid_long_credit", "credit_5y", True),
    FundSpec("007562", "mid_long_credit", "credit_5y", True),
    FundSpec("015736", "mid_long_credit", "credit_5y", True),
    FundSpec("003102", "mid_long_credit", "credit_5y", True, proxy_for="015736"),
    FundSpec("020082", "mid_long_credit", "credit_5y", True),
    FundSpec("000032", "mid_long_credit", "credit_5y", True, proxy_for="020082"),
    FundSpec("400030", "mid_long_credit", "credit_5y", True),
    FundSpec("003376", "rate_long", "term_10_1", True),
    FundSpec("110008", "mid_long_credit", "credit_5y", False),
)

# 10 deduplicated pure-bond series with multi-year history (A-shares substitute for short D-shares + 003376)
EXTENDED_PURE_CODES = {
    "004155",
    "007194",
    "007097",
    "006484",
    "001235",
    "007562",
    "003102",
    "000032",
    "400030",
    "003376",
}


def compute_max_drawdown_info(dates: pd.Series, nav: pd.Series) -> tuple[float, str, str]:
    arr = nav.to_numpy(dtype=float)
    dt_arr = dates.dt.strftime("%Y-%m-%d").to_numpy()
    if len(arr) < 2:
        return 0.0, "", ""
    peak = arr[0]
    peak_idx = 0
    best_dd = 0.0
    best_p, best_t = dt_arr[0], dt_arr[0]
    for i in range(1, len(arr)):
        if arr[i] > peak:
            peak = arr[i]
            peak_idx = i
        dd = arr[i] / peak - 1.0
        if dd < best_dd:
            best_dd = dd
            best_p, best_t = dt_arr[peak_idx], dt_arr[i]
    return best_dd * 100.0, best_p, best_t


def compute_fund_profile(
    spec: FundSpec,
    meta_row: pd.Series,
    nav_df: pd.DataFrame,
    macro_df: pd.DataFrame,
) -> dict[str, Any]:
    """Compute descriptive stats and empirical duration regression vs ChinaBond tenors."""
    sub = nav_df[nav_df["date"] >= pd.Timestamp(EVAL_START)].copy()
    if len(sub) < 60:
        sub = nav_df.copy()

    sub = sub.sort_values("date").reset_index(drop=True)
    sub["ret"] = sub["reinvested_nav"].pct_change()

    n_days = len(sub)
    years = max((sub["date"].iloc[-1] - sub["date"].iloc[0]).days / 365.25, 0.1)
    cagr = (sub["reinvested_nav"].iloc[-1] / sub["reinvested_nav"].iloc[0]) ** (1.0 / years) - 1.0
    vol = float(sub["ret"].dropna().std() * math.sqrt(252.0))
    sharpe_15 = (cagr - 0.015) / vol if vol > 0 else np.nan
    mdd_pct, _, _ = compute_max_drawdown_info(sub["date"], sub["reinvested_nav"])
    r21 = (sub["reinvested_nav"] / sub["reinvested_nav"].shift(21) - 1.0) * 100.0

    merged = pd.merge_asof(
        sub[["date", "reinvested_nav"]],
        macro_df[["date", "tsy_y1", "tsy_y3", "tsy_y5", "tsy_y10", "credit_3y_bps"]],
        on="date",
        direction="backward",
        tolerance=pd.Timedelta(days=5),
    ).set_index("date")

    weekly = merged.resample("W-FRI").last().dropna()
    best_tenor = "?"
    best_r2 = -1.0
    best_dur = np.nan
    multi_r2 = np.nan

    if len(weekly) >= 25:
        y_ret = np.log(weekly["reinvested_nav"] / weekly["reinvested_nav"].shift(1)).dropna()
        d_macro = weekly[["tsy_y1", "tsy_y3", "tsy_y5", "tsy_y10"]].diff().loc[y_ret.index]
        d_cs = (weekly["credit_3y_bps"] / 100.0).diff().loc[y_ret.index]

        for tenor_col, label in (("tsy_y1", "1Y"), ("tsy_y3", "3Y"), ("tsy_y5", "5Y"), ("tsy_y10", "10Y")):
            valid = y_ret.notna() & d_macro[tenor_col].notna()
            if valid.sum() >= 20:
                x = d_macro.loc[valid, tenor_col].to_numpy() / 100.0
                y = y_ret.loc[valid].to_numpy()
                X = np.column_stack([np.ones(len(x)), x])
                coef, _, _, _ = np.linalg.lstsq(X, y, rcond=None)
                y_hat = X @ coef
                ss_res = float(np.sum((y - y_hat) ** 2))
                ss_tot = float(np.sum((y - y.mean()) ** 2))
                r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0
                if r2 > best_r2:
                    best_r2 = r2
                    best_tenor = label
                    best_dur = -float(coef[1])

        X_cols = pd.DataFrame(
            {
                "dy1": d_macro["tsy_y1"] / 100.0,
                "dy3": d_macro["tsy_y3"] / 100.0,
                "dy10": d_macro["tsy_y10"] / 100.0,
                "dcs": d_cs,
            }
        )
        valid_m = y_ret.notna() & X_cols.notna().all(axis=1)
        if valid_m.sum() >= 30:
            Xm = np.column_stack([np.ones(valid_m.sum()), X_cols.loc[valid_m].to_numpy()])
            ym = y_ret.loc[valid_m].to_numpy()
            cm, _, _, _ = np.linalg.lstsq(Xm, ym, rcond=None)
            y_hat_m = Xm @ cm
            ss_res_m = float(np.sum((ym - y_hat_m) ** 2))
            ss_tot_m = float(np.sum((ym - ym.mean()) ** 2))
            multi_r2 = 1.0 - ss_res_m / ss_tot_m if ss_tot_m > 0 else 0.0

    return {
        "code": spec.code,
        "name": str(meta_row["name"]),
        "bucket": spec.bucket if spec.is_pure_bond else "secondary_bond_control",
        "stock_pct": float(meta_row["stock_pct"] or 0.0),
        "bond_pct": float(meta_row["bond_pct"] or 0.0),
        "start_date": sub["date"].iloc[0].strftime("%Y-%m-%d"),
        "end_date": sub["date"].iloc[-1].strftime("%Y-%m-%d"),
        "n_days": n_days,
        "cagr_pct": cagr * 100.0,
        "vol_pct": vol * 100.0,
        "sharpe": sharpe_15,
        "mdd_pct": mdd_pct,
        "worst_21d_pct": float(r21.min()) if r21.notna().any() else np.nan,
        "best_tenor": best_tenor,
        "eff_dur": best_dur,
        "single_r2": best_r2,
        "multi_r2": multi_r2,
    }


def build_research_panel(
    spec: FundSpec,
    nav_df: pd.DataFrame,
    macro_df: pd.DataFrame,
) -> pd.DataFrame:
    """Use the frozen V2 scoring engine and attach research single-factors + forward targets."""
    panel = compute_scored_panel(spec.bucket, nav_df, macro_df)
    panel["code"] = spec.code
    panel["bucket"] = spec.bucket if spec.is_pure_bond else "secondary_bond_control"
    panel["is_pure_bond"] = spec.is_pure_bond

    bt = get_bucket_meta(spec.bucket).bench_tenor
    panel["daily_ret"] = panel["reinvested_nav"].pct_change()
    panel["vol_252d"] = panel["daily_ret"].rolling(252, min_periods=120).std()
    panel["monthly_vol_pct"] = panel["vol_252d"] * math.sqrt(21.0) * 100.0

    roll_max_120 = panel["reinvested_nav"].rolling(120, min_periods=60).max()
    roll_max_60 = panel["reinvested_nav"].rolling(60, min_periods=30).max()
    panel["f_nav_dd_z"] = (panel["reinvested_nav"] / roll_max_120 - 1.0).abs() / panel["vol_252d"].clip(lower=1e-4)
    panel["f_nav_dd_60d_bps"] = -(panel["reinvested_nav"] / roll_max_60 - 1.0) * 10000.0
    panel["f_nav_rsi14_inv"] = 100.0 - panel["nav_rsi14"]
    panel["f_carry_spread"] = panel["carry_bps"]
    panel["f_yield_pct_3y"] = panel["yield_3y_pct"]
    panel["f_yield_pct_1y"] = panel["yield_1y_pct"]
    panel["f_yield_vs_ma60"] = panel["yield_vs_ma60_bps"]
    panel["f_term_spread"] = panel["term_10_1_bps"]
    panel["f_term_spread_pct_3y"] = panel["term_10_1_pct_3y"]
    panel["f_credit_spread"] = panel["credit_3y_bps"]
    panel["f_credit_spread_pct_3y"] = panel["credit_3y_pct_3y"]

    # Forward returns, forward 63d max drawdown, and underwater days using T+1 tradable NAV:
    # A 21:30 signal on day t executes at day t+1 closing NAV (nav_arr[i + 1]).
    nav_arr = panel["reinvested_nav"].to_numpy(dtype=float)
    for h in (21, 63, 126, 252):
        fwd = np.full(len(nav_arr), np.nan)
        for i in range(len(nav_arr) - 1 - h):
            entry = nav_arr[i + 1]
            exit_ = nav_arr[i + 1 + h]
            if entry > 0 and exit_ > 0:
                fwd[i] = ((exit_ / entry) ** (252.0 / h) - 1.0) * 100.0
        panel[f"fwd_ann_{h}d"] = fwd

    fwd_mdd63 = np.full(len(nav_arr), np.nan)
    uw_days63 = np.full(len(nav_arr), np.nan)
    for i in range(len(nav_arr) - 1 - 63):
        window = nav_arr[i + 1 : i + 1 + 64]
        peaks = np.maximum.accumulate(window)
        fwd_mdd63[i] = float(np.min(window / peaks - 1.0)) * 100.0
        uw_days63[i] = float(np.sum(window[1:] < nav_arr[i + 1]))
    panel["fwd_mdd_63d"] = fwd_mdd63
    panel["uw_days_63d"] = uw_days63

    # Build human-readable risk reason summary
    reasons = []
    for _, r in panel.iterrows():
        parts = []
        if r.get("risk_overheat"):
            parts.append("利率急下过热")
        if r.get("risk_neg_carry"):
            parts.append("低估负Carry追高")
        if r.get("risk_tight_cs"):
            parts.append("信用利差极度压缩")
        reasons.append(",".join(parts))
    panel["risk_reason"] = reasons
    return panel


def spearman_ic(x: pd.Series, y: pd.Series) -> float:
    valid = x.notna() & y.notna()
    if valid.sum() < 30:
        return np.nan
    xs = x[valid].rank(method="average")
    ys = y[valid].rank(method="average")
    if xs.nunique() < 2 or ys.nunique() < 2:
        return np.nan
    return float(xs.corr(ys))


def quintile_spread_bps(x: pd.Series, y_pct: pd.Series) -> float:
    valid = x.notna() & y_pct.notna()
    if valid.sum() < 50:
        return np.nan
    sub = pd.DataFrame({"x": x[valid], "y": y_pct[valid]})
    try:
        sub["q"] = pd.qcut(sub["x"].rank(method="first"), 5, labels=[1, 2, 3, 4, 5])
    except ValueError:
        return np.nan
    return float((sub.loc[sub["q"] == 5, "y"].mean() - sub.loc[sub["q"] == 1, "y"].mean()) * 100.0)


def run_single_factor_analysis(panels: dict[str, pd.DataFrame]) -> pd.DataFrame:
    factors = [
        ("f_yield_pct_3y", "基准收益率 3Y滚动分位"),
        ("f_yield_pct_1y", "基准收益率 1Y滚动分位"),
        ("f_carry_spread", "Carry利差 (Bench-FDR007_MA20, bps)"),
        ("f_credit_spread", "AAA信用利差 3Y (bps)"),
        ("f_yield_vs_ma60", "收益率偏离MA60 (bps)"),
        ("nav_ret5_bps", "近5日净值企稳动量 (bps)"),
        ("f_term_spread_pct_3y", "期限利差 10Y-1Y 3Y分位"),
        ("f_nav_dd_z", "净值120d回撤/波动率 (Z)"),
        ("f_nav_rsi14_inv", "净值超卖 (100-RSI14)"),
    ]
    pure_codes = [c for c in EXTENDED_PURE_CODES if c in panels]
    rows = []
    for fcol, flabel in factors:
        per_fund = []
        for code in pure_codes:
            ev = panels[code]
            ev = ev[ev["date"] >= pd.Timestamp(EVAL_START)]
            if len(ev) < 120:
                continue
            per_fund.append(
                {
                    "ic_21": spearman_ic(ev[fcol], ev["fwd_ann_21d"]),
                    "ic_63": spearman_ic(ev[fcol], ev["fwd_ann_63d"]),
                    "ic_126": spearman_ic(ev[fcol], ev["fwd_ann_126d"]),
                    "ic_252": spearman_ic(ev[fcol], ev["fwd_ann_252d"]),
                    "ic_mdd63": spearman_ic(ev[fcol], ev["fwd_mdd_63d"]),
                    "q_spr_63": quintile_spread_bps(ev[fcol], ev["fwd_ann_63d"]),
                    "q_spr_126": quintile_spread_bps(ev[fcol], ev["fwd_ann_126d"]),
                }
            )
        pf_df = pd.DataFrame(per_fund)
        rows.append(
            {
                "label": flabel,
                "ic_21": pf_df["ic_21"].mean(),
                "ic_63": pf_df["ic_63"].mean(),
                "ic_126": pf_df["ic_126"].mean(),
                "ic_252": pf_df["ic_252"].mean(),
                "ic_mdd63": pf_df["ic_mdd63"].mean(),
                "q_spr_63_bps": pf_df["q_spr_63"].mean(),
                "q_spr_126_bps": pf_df["q_spr_126"].mean(),
            }
        )
    return pd.DataFrame(rows)


def _valid_rate(series: pd.Series, predicate) -> float:
    valid = series.dropna()
    if valid.empty:
        return np.nan
    return float(predicate(valid).mean() * 100.0)


def _valid_pair_rate(df: pd.DataFrame, col_a: str, col_b: str, predicate) -> float:
    valid = df[df[col_a].notna() & df[col_b].notna()]
    if valid.empty:
        return np.nan
    return float(predicate(valid).mean() * 100.0)


def evaluate_v2_monotonicity(panels: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Evaluate frozen V2 5-level monotonicity across full sample and two sub-periods."""
    pure_codes = [c for c in EXTENDED_PURE_CODES if c in panels]
    all_ev = pd.concat(
        [panels[c][panels[c]["date"] >= pd.Timestamp(EVAL_START)] for c in pure_codes],
        ignore_index=True,
    )
    all_ev = all_ev[all_ev["score"].notna()].copy()

    periods = (
        ("Full 2019-2026", "2019-01-01", "2026-12-31"),
        ("Sub 2019-2022", "2019-01-01", "2022-12-31"),
        ("Sub 2023-2026", "2023-01-01", "2026-12-31"),
    )
    rows = []
    for pname, s_dt, e_dt in periods:
        sub = all_ev[(all_ev["date"] >= s_dt) & (all_ev["date"] <= e_dt)]
        total_n = len(sub)
        for _, lvl, _ in LEVELS:
            g = sub[sub["effective_level"] == lvl]
            n = len(g)
            rows.append(
                {
                    "period": pname,
                    "level": lvl,
                    "count": n,
                    "pct": (n / total_n * 100.0) if total_n else 0.0,
                    "fwd_ann_63d": g["fwd_ann_63d"].mean() if n else np.nan,
                    "win_63d_pct": _valid_rate(g["fwd_ann_63d"], lambda s: s > 0),
                    "fwd_ann_126d": g["fwd_ann_126d"].mean() if n else np.nan,
                    "fwd_ann_252d": g["fwd_ann_252d"].mean() if n else np.nan,
                    "fwd_mdd_63d": g["fwd_mdd_63d"].mean() if n else np.nan,
                    "p_dd_gt_05": _valid_rate(g["fwd_mdd_63d"], lambda s: s < -0.5),
                }
            )
    return pd.DataFrame(rows)


def run_lump_sum_entry_quality(panels: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Compare non-DCA lump-sum entry outcomes across V2 opportunity & risk regimes."""
    pure_codes = [c for c in EXTENDED_PURE_CODES if c in panels]
    all_ev = pd.concat(
        [panels[c][panels[c]["date"] >= pd.Timestamp(EVAL_START)] for c in pure_codes],
        ignore_index=True,
    )
    all_ev = all_ev[all_ev["score"].notna()].copy()

    eligible_75 = pd.Series(
        [
            is_opportunity_eligible(float(s), str(lvl), 75.0, QUAL_PURE_BOND, False)
            for s, lvl in zip(all_ev["score"], all_ev["effective_level"])
        ],
        index=all_ev.index,
    )
    eligible_60 = pd.Series(
        [
            is_opportunity_eligible(float(s), str(lvl), 60.0, QUAL_PURE_BOND, False)
            for s, lvl in zip(all_ev["score"], all_ev["effective_level"])
        ],
        index=all_ev.index,
    )

    cohorts = (
        ("STRONG+ (>=75, 无飞刀)", eligible_75),
        ("MODERATE+ (>=60)", eligible_60),
        ("WATCH+ (>=45)", all_ev["effective_level"].isin(["WATCH", "MODERATE", "STRONG", "RARE"])),
        ("全样本基准 (All Days)", pd.Series(True, index=all_ev.index)),
        ("低风险正常日 (Normal)", ~all_ev["risk_flag"]),
        ("风险预警日 (RISK_ON)", all_ev["risk_flag"]),
    )
    rows = []
    total_n = len(all_ev)
    for label, mask in cohorts:
        g = all_ev[mask]
        n = len(g)
        rows.append(
            {
                "cohort": label,
                "obs": n,
                "share_pct": (n / total_n * 100.0) if total_n else 0.0,
                "fwd_63d": g["fwd_ann_63d"].mean() if n else np.nan,
                "fwd_126d": g["fwd_ann_126d"].mean() if n else np.nan,
                "fwd_252d": g["fwd_ann_252d"].mean() if n else np.nan,
                "win_63d_pct": _valid_rate(g["fwd_ann_63d"], lambda s: s > 0),
                "avg_mdd_63d": g["fwd_mdd_63d"].mean() if n else np.nan,
                "p_mdd_lt_05": _valid_rate(g["fwd_mdd_63d"], lambda s: s < -0.5),
                "p_dd_gt_1mvol": _valid_pair_rate(
                    g, "fwd_mdd_63d", "monthly_vol_pct", lambda d: d["fwd_mdd_63d"].abs() > d["monthly_vol_pct"]
                ),
                "uw_days_63d": g["uw_days_63d"].mean() if n else np.nan,
            }
        )
    return pd.DataFrame(rows)


def run_risk_rotation_backtest(
    panels: dict[str, pd.DataFrame],
    short_park_panel: Optional[pd.DataFrame] = None,
) -> pd.DataFrame:
    """Simulate low-turnover risk-avoidance switching (>=3d confirmation, >=7d min hold)."""
    cash_daily_ret = (1.015) ** (1.0 / 252.0) - 1.0
    short_ret_map: dict[pd.Timestamp, float] = {}
    if short_park_panel is not None and not short_park_panel.empty:
        sp = short_park_panel.sort_values("date").copy()
        sp["ret"] = sp["reinvested_nav"].pct_change().fillna(0.0)
        short_ret_map = dict(zip(sp["date"], sp["ret"]))

    rows = []
    for spec in FUND_SPECS:
        if not spec.is_pure_bond or spec.code == "007194":
            continue
        df = panels.get(spec.code)
        if df is None:
            continue
        ev = df[(df["date"] >= pd.Timestamp(EVAL_START)) & df["score"].notna()].sort_values("date").reset_index(drop=True)
        if len(ev) < 250:
            continue

        years = max((ev["date"].iloc[-1] - ev["date"].iloc[0]).days / 365.25, 0.25)

        def simulate(park_mode: str) -> dict[str, float]:
            state = "BOND"
            last_switch_dt = ev["date"].iloc[0]
            consec_risk = 0
            consec_clear = 0
            equity_curve = [1.0]
            switches = 0
            bond_days = 0

            for i in range(1, len(ev)):
                dt = ev["date"].iloc[i]
                prev_dt = ev["date"].iloc[i - 1]
                risk_prev = bool(ev["risk_flag"].iloc[i - 1])
                lvl_prev = str(ev["effective_level"].iloc[i - 1])
                bond_ret = float(ev["reinvested_nav"].iloc[i] / ev["reinvested_nav"].iloc[i - 1] - 1.0)

                # Realize return for current day i using state settled at close of i-1 (T+1 settlement)
                if state == "BOND":
                    bond_days += 1
                    day_ret = bond_ret
                else:
                    if park_mode == "short_007194" and dt in short_ret_map:
                        day_ret = short_ret_map[dt]
                    else:
                        day_ret = cash_daily_ret

                equity_curve.append(equity_curve[-1] * (1.0 + day_ret))

                # Update persistence counters using signals known at close of prev_dt
                if risk_prev:
                    consec_risk += 1
                    consec_clear = 0
                else:
                    consec_clear += 1
                    consec_risk = 0

                days_held = (dt - last_switch_dt).days
                if days_held >= 7:
                    if state == "BOND" and consec_risk >= 3:
                        state = "SAFE"
                        last_switch_dt = dt
                        switches += 1
                    elif state == "SAFE" and (consec_clear >= 3 or lvl_prev in ("MODERATE", "STRONG", "RARE")):
                        state = "BOND"
                        last_switch_dt = dt
                        switches += 1

            curve = np.array(equity_curve, dtype=float)
            cagr = (curve[-1] ** (1.0 / years) - 1.0) * 100.0
            peaks = np.maximum.accumulate(curve)
            mdd = float(np.min(curve / peaks - 1.0)) * 100.0
            calmar = cagr / abs(mdd) if mdd < 0 else np.nan
            return {
                "cagr": cagr,
                "mdd": mdd,
                "calmar": calmar,
                "switches_yr": switches / years,
                "bond_pct": bond_days / max(1, len(ev) - 1) * 100.0,
            }

        # Buy & Hold
        bh_curve = (ev["reinvested_nav"] / ev["reinvested_nav"].iloc[0]).to_numpy(dtype=float)
        bh_cagr = (bh_curve[-1] ** (1.0 / years) - 1.0) * 100.0
        bh_peaks = np.maximum.accumulate(bh_curve)
        bh_mdd = float(np.min(bh_curve / bh_peaks - 1.0)) * 100.0
        bh_calmar = bh_cagr / abs(bh_mdd) if bh_mdd < 0 else np.nan

        sim_short = simulate("short_007194")
        sim_mmf = simulate("mmf")
        rows.append(
            {
                "code": spec.code,
                "bucket": spec.bucket,
                "bh_cagr": bh_cagr,
                "bh_mdd": bh_mdd,
                "bh_calmar": bh_calmar,
                "rot_short_cagr": sim_short["cagr"],
                "rot_short_mdd": sim_short["mdd"],
                "rot_short_calmar": sim_short["calmar"],
                "rot_mmf_cagr": sim_mmf["cagr"],
                "rot_mmf_mdd": sim_mmf["mdd"],
                "switches_yr": sim_short["switches_yr"],
                "bond_time_pct": sim_short["bond_pct"],
            }
        )
    return pd.DataFrame(rows)


def run_risk_warning_episodes(panels: dict[str, pd.DataFrame]) -> tuple[pd.DataFrame, pd.DataFrame]:
    pure_codes = [c for c in EXTENDED_PURE_CODES if c in panels]
    all_ev = pd.concat(
        [panels[c][panels[c]["date"] >= pd.Timestamp(EVAL_START)] for c in pure_codes],
        ignore_index=True,
    )
    all_ev = all_ev[all_ev["score"].notna()].copy()

    summary_rows = []
    for flagged, label in ((True, "风险预警触发 (RISK_ON)"), (False, "正常状态 (NORMAL)")):
        g = all_ev[all_ev["risk_flag"] == flagged]
        excess_prob = _valid_pair_rate(
            g, "fwd_mdd_63d", "monthly_vol_pct", lambda d: d["fwd_mdd_63d"].abs() > d["monthly_vol_pct"]
        )
        summary_rows.append(
            {
                "regime": label,
                "obs": len(g),
                "pct": len(g) / len(all_ev) * 100.0 if len(all_ev) else 0.0,
                "fwd_ann_63d": g["fwd_ann_63d"].mean(),
                "fwd_ann_126d": g["fwd_ann_126d"].mean(),
                "avg_fwd_mdd63": g["fwd_mdd_63d"].mean(),
                "dd_gt_1mvol_prob": excess_prob,
            }
        )

    all_ev["ym"] = all_ev["date"].dt.to_period("M").astype(str)
    ep = (
        all_ev.groupby("ym", as_index=False)
        .agg(
            flag_rate=("risk_flag", "mean"),
            fwd_ann_63d=("fwd_ann_63d", "mean"),
            avg_mdd_63d=("fwd_mdd_63d", "mean"),
            top_reason=("risk_reason", lambda s: s[s != ""].mode().iloc[0] if (s != "").any() else ""),
        )
    )
    ep = ep[ep["flag_rate"] >= 0.35].sort_values("ym")
    return pd.DataFrame(summary_rows), ep


def build_current_snapshot(panels: dict[str, pd.DataFrame], meta_df: pd.DataFrame) -> pd.DataFrame:
    meta_map = meta_df.set_index("code").to_dict("index")
    spec_map = {s.code: s for s in FUND_SPECS}
    rows = []
    for code in USER_FUNDS:
        df = panels.get(code)
        if df is None or df.empty:
            continue
        last = df[df["score"].notna()].iloc[-1]
        m = meta_map.get(code, {})
        spec = spec_map[code]
        rows.append(
            {
                "code": code,
                "name": m.get("name", code),
                "bucket": spec.bucket if spec.is_pure_bond else "secondary_bond",
                "date": last["date"].strftime("%Y-%m-%d"),
                "bench_y": last["bench_yield"],
                "y_pct3y": last["yield_3y_pct"] * 100.0,
                "carry_bps": last["carry_bps"],
                "cs3y_bps": last["credit_3y_bps"],
                "y_vs_ma60": last["yield_vs_ma60_bps"],
                "ret5_bps": last["nav_ret5_bps"],
                "score": last["score"],
                "eff_level": last["effective_level"] + ("(锁)" if last["knife_capped"] else ""),
                "risk": last["risk_reason"] if bool(last["risk_flag"]) else "正常",
            }
        )
    return pd.DataFrame(rows)


def _df_to_md(df: pd.DataFrame, float_formats: Optional[dict[str, str]] = None) -> str:
    float_formats = float_formats or {}
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "| " + " | ".join(["---"] * len(cols)) + " |"]
    for _, row in df.iterrows():
        vals = []
        for c in cols:
            v = row[c]
            if isinstance(v, float) and np.isnan(v):
                vals.append("-")
            elif c in float_formats and isinstance(v, (int, float, np.floating)):
                vals.append(format(float(v), float_formats[c]))
            elif isinstance(v, (float, np.floating)):
                vals.append(f"{float(v):.2f}")
            else:
                vals.append(str(v))
        lines.append("| " + " | ".join(vals) + " |")
    return "\n".join(lines)


def generate_report(conn: sqlite3.Connection) -> str:
    meta_df = load_all_fund_meta(conn)
    meta_map = meta_df.set_index("code")
    wide = load_yield_wide(conn)
    macro_df = prepare_macro_features(wide)

    profiles = []
    panels: dict[str, pd.DataFrame] = {}
    for spec in FUND_SPECS:
        nav_df = load_fund_nav(conn, spec.code)
        if nav_df.empty:
            continue
        profiles.append(compute_fund_profile(spec, meta_map.loc[spec.code], nav_df, macro_df))
        panels[spec.code] = build_research_panel(spec, nav_df, macro_df)

    prof_df = pd.DataFrame(profiles)
    ic_df = run_single_factor_analysis(panels)
    v2_mono = evaluate_v2_monotonicity(panels)
    lump_df = run_lump_sum_entry_quality(panels)
    rot_df = run_risk_rotation_backtest(panels, short_park_panel=panels.get("007194"))
    risk_sum, risk_ep = run_risk_warning_episodes(panels)
    snap_df = build_current_snapshot(panels, meta_df)

    sections: list[str] = []
    sections.append("# 中国场外债券基金机会评分实证验证报告 — V2 终版 (2019–2026)")
    sections.append(
        f"\n- **数据范围**: 中债收益率曲线 & 银行间回购利率 `{wide['date'].min().date()}` 至 `{wide['date'].max().date()}`"
        f"（共 `{len(wide)}` 个交易日）；严格 Point-in-Time 因果对齐，评估窗口 `{EVAL_START}` 起（2018 年作预热窗）。"
    )
    sections.append(
        "- **成交口径（T+1 可成交净值）**: 鉴于每日 `21:30` 发布当日评分信号，场外申购最早按 **下一交易日（`t+1`）收盘净值** 成交，"
        "所有前瞻收益率、最大回撤及水下天数均以 `t+1` 收盘净值为买入起点；汇总样本单位为「**基金 × 交易日**」，"
        "所有胜率与回撤概率分母均严格剔除不足窗口长度或缺失波动率的无效观测。"
    )
    sections.append(
        "- **固化模型**: V2 宏观利率+信用利差锚定评分（`src/scoring.py` 单一真源）："
        "3Y国债分位(25) + 1Y国债分位(15) + Carry利差(20) + AAA信用利差(15) + 收益率偏离MA60(15) + 5日净值企稳(10)，"
        "叠加防接飞刀封顶与低噪音战术风险预警。全样本中 `RARE` 仅占约 1.6%（主要集中于 2020-09/10 熊尾），中期 252 日收益仍显优但 63 日均值受当时二次探底拖累。"
    )

    sections.append("\n## Part A: 基金画像与实证久期回归校准\n")
    sections.append(
        _df_to_md(
            prof_df[
                [
                    "code",
                    "name",
                    "bucket",
                    "stock_pct",
                    "bond_pct",
                    "start_date",
                    "end_date",
                    "cagr_pct",
                    "vol_pct",
                    "sharpe",
                    "mdd_pct",
                    "worst_21d_pct",
                    "best_tenor",
                    "eff_dur",
                    "single_r2",
                    "multi_r2",
                ]
            ],
            {
                "stock_pct": ".1f",
                "bond_pct": ".1f",
                "cagr_pct": ".2f",
                "vol_pct": ".2f",
                "sharpe": ".2f",
                "mdd_pct": ".2f",
                "worst_21d_pct": ".2f",
                "eff_dur": ".2f",
                "single_r2": ".2f",
                "multi_r2": ".2f",
            },
        )
    )

    sections.append("\n## Part B: 单因子 Point-in-Time 预测力 (10条纯债序列汇总)\n")
    sections.append(
        _df_to_md(
            ic_df,
            {
                "ic_21": "+.3f",
                "ic_63": "+.3f",
                "ic_126": "+.3f",
                "ic_252": "+.3f",
                "ic_mdd63": "+.3f",
                "q_spr_63_bps": "+.0f",
                "q_spr_126_bps": "+.0f",
            },
        )
    )

    sections.append("\n## Part C: 固化 V2 模型五档单调性检验 (全样本 & 分时期)\n")
    sections.append(
        _df_to_md(
            v2_mono,
            {
                "pct": ".1f",
                "fwd_ann_63d": ".2f",
                "win_63d_pct": ".1f",
                "fwd_ann_126d": ".2f",
                "fwd_ann_252d": ".2f",
                "fwd_mdd_63d": ".2f",
                "p_dd_gt_05": ".1f",
            },
        )
    )

    sections.append("\n## Part D1: 非定投单笔建仓质量对比 (Lump-Sum Entry Quality)\n")
    sections.append(
        _df_to_md(
            lump_df,
            {
                "share_pct": ".1f",
                "fwd_63d": ".2f",
                "fwd_126d": ".2f",
                "fwd_252d": ".2f",
                "win_63d_pct": ".1f",
                "avg_mdd_63d": ".2f",
                "p_mdd_lt_05": ".1f",
                "p_dd_gt_1mvol": ".1f",
                "uw_days_63d": ".1f",
            },
        )
    )

    sections.append("\n## Part D2: 低换手风险规避切换回测 (连续3日确认 + 最低持有7天)\n")
    sections.append(
        _df_to_md(
            rot_df,
            {
                "bh_cagr": ".2f",
                "bh_mdd": ".2f",
                "bh_calmar": ".2f",
                "rot_short_cagr": ".2f",
                "rot_short_mdd": ".2f",
                "rot_short_calmar": ".2f",
                "rot_mmf_cagr": ".2f",
                "rot_mmf_mdd": ".2f",
                "switches_yr": ".1f",
                "bond_time_pct": ".1f",
            },
        )
    )

    sections.append("\n## Part E: 低噪音战术风险预警验证\n")
    sections.append(
        _df_to_md(
            risk_sum,
            {
                "pct": ".1f",
                "fwd_ann_63d": ".2f",
                "fwd_ann_126d": ".2f",
                "avg_fwd_mdd63": ".2f",
                "dd_gt_1mvol_prob": ".1f",
            },
        )
    )
    sections.append("\n### 历史风险预警集中触发月份 (>=35% 纯债基触发)\n")
    if not risk_ep.empty:
        sections.append(
            _df_to_md(
                risk_ep,
                {"flag_rate": ".0%", "fwd_ann_63d": ".2f", "avg_mdd_63d": ".2f"},
            )
        )

    sections.append("\n## Part F: 用户关注 10 只基金最新 V2 快照\n")
    sections.append(
        _df_to_md(
            snap_df,
            {
                "bench_y": ".2f",
                "y_pct3y": ".0f",
                "carry_bps": "+.0f",
                "cs3y_bps": ".0f",
                "y_vs_ma60": "+.1f",
                "ret5_bps": "+.0f",
                "score": ".1f",
            },
        )
    )

    return "\n".join(sections) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description="Empirical validation for frozen V2 bond scoring")
    parser.add_argument("--db", type=Path, default=DEFAULT_DB_PATH, help="SQLite cache path")
    parser.add_argument("--refresh", action="store_true", help="Force re-fetch macro and fund data")
    parser.add_argument("--save-report", type=Path, default=None, help="Optional markdown output path")
    args = parser.parse_args()

    conn = ensure_research_dataset(db_path=args.db, refresh=args.refresh)
    report = generate_report(conn)
    print(report)
    if args.save_report is not None:
        out_path = args.save_report if args.save_report.is_absolute() else PROJECT_ROOT / args.save_report
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(report, encoding="utf-8")
        print(f"\nSaved report to {out_path}")


if __name__ == "__main__":
    main()
