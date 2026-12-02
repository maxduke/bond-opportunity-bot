"""Frozen V2 point-in-time bond scoring engine (Single Source of Truth)."""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from typing import Any, Optional

import numpy as np
import pandas as pd

from .presets import get_bucket_meta

LEVELS: tuple[tuple[float, str, str], ...] = (
    (0.0, "NEUTRAL", "⚪"),
    (45.0, "WATCH", "🟡"),
    (60.0, "MODERATE", "🟢"),
    (75.0, "STRONG", "🟢"),
    (85.0, "RARE", "🔥"),
)

LEVEL_RANK: dict[str, int] = {name: idx for idx, (_, name, _) in enumerate(LEVELS)}

EQUITY_WARNING_PCT = 2.0

QUAL_PURE_BOND = "pure_bond"
QUAL_EQUITY_HYBRID = "equity_hybrid"
QUAL_UNVERIFIED = "unverified"


def classify_fund_qualification(
    stock_pct: Optional[float],
    preset_is_pure: Optional[bool] = None,
) -> tuple[str, Optional[str]]:
    """Classify pure-bond eligibility dynamically from latest stock disclosure and preset."""
    if stock_pct is not None and math.isfinite(stock_pct):
        if stock_pct > EQUITY_WARNING_PCT:
            return (
                QUAL_EQUITY_HYBRID,
                f"含权提示：最新披露股票仓位 {stock_pct:.1f}%，属固收+/二级债基，不参与纯债入场提醒",
            )
        if preset_is_pure is False:
            return (
                QUAL_EQUITY_HYBRID,
                "含权提示：预设标注为非纯债/含权基金，不参与纯债入场提醒",
            )
        return (QUAL_PURE_BOND, None)

    if preset_is_pure is False:
        return (
            QUAL_EQUITY_HYBRID,
            "含权提示：预设标注为非纯债/含权基金，不参与纯债入场提醒",
        )
    return (
        QUAL_UNVERIFIED,
        "资格待确认：暂未获取到最新股票仓位披露，暂不参与纯债入场提醒",
    )


def is_opportunity_eligible(
    score: float,
    effective_level: str,
    min_score: float,
    qualification: str = QUAL_PURE_BOND,
    is_stale: bool = False,
) -> bool:
    """Single source of truth for pure-bond threshold eligibility across runtime & backtest."""
    if is_stale or qualification != QUAL_PURE_BOND:
        return False
    if not math.isfinite(score) or score < float(min_score):
        return False
    required_level = classify_level(float(min_score))
    return LEVEL_RANK.get(str(effective_level), 0) >= LEVEL_RANK.get(required_level, 0)


@dataclass(frozen=True)
class MacroOverview:
    """Latest ChinaBond curve, repo funding, and credit spread snapshot."""

    date: str
    tsy_y1: Optional[float]
    tsy_y1_pct3y: Optional[float]
    tsy_y3: Optional[float]
    tsy_y3_pct3y: Optional[float]
    tsy_y5: Optional[float]
    tsy_y5_pct3y: Optional[float]
    tsy_y10: Optional[float]
    tsy_y10_pct3y: Optional[float]
    tsy_y30: Optional[float]
    fdr007: Optional[float]
    fdr007_ma20: Optional[float]
    credit_3y_bps: Optional[float]
    credit_3y_pct3y: Optional[float]
    credit_5y_bps: Optional[float]
    credit_5y_pct3y: Optional[float]
    repo_date: Optional[str] = None


@dataclass(frozen=True)
class BondSnapshot:
    """Complete point-in-time evaluation snapshot for one bond fund."""

    fund_code: str
    fund_name: str
    bucket: str
    bucket_label: str
    bench_tenor: str
    tenor_label: str
    nav_date: str
    macro_date: str
    score: float
    raw_level: str
    effective_level: str
    knife_capped: bool
    risk_flag: bool
    risk_reasons: tuple[str, ...]
    equity_warning: Optional[str]
    yield_3y_score: float
    yield_1y_score: float
    carry_score: float
    credit_spread_score: float
    yield_ma60_score: float
    stabilization_score: float
    bench_yield: Optional[float]
    yield_3y_pct: Optional[float]
    yield_1y_pct: Optional[float]
    fdr007_ma20: Optional[float]
    carry_bps: Optional[float]
    credit_3y_bps: Optional[float]
    yield_vs_ma60_bps: Optional[float]
    yield_chg5_bps: Optional[float]
    yield_chg20_bps: Optional[float]
    nav_ret5_bps: Optional[float]
    nav_rsi14: Optional[float]
    unit_nav: Optional[float]
    reinv_nav: Optional[float]
    prev_score: Optional[float] = None
    score_delta: Optional[float] = None
    factor_deltas: Optional[dict[str, float]] = None
    qualification: str = QUAL_PURE_BOND
    is_stale: bool = False
    stale_reasons: tuple[str, ...] = ()

    def to_breakdown_dict(self) -> dict[str, Any]:
        """Serialize complete snapshot metrics to a JSON-safe dictionary."""
        data = asdict(self)
        data["risk_reasons"] = list(self.risk_reasons)
        data["stale_reasons"] = list(self.stale_reasons)
        return data


def _finite_or_none(val: Any) -> Optional[float]:
    if val is None:
        return None
    try:
        num = float(val)
    except (TypeError, ValueError):
        return None
    return num if math.isfinite(num) else None


def wilder_rsi(series: pd.Series, period: int = 14) -> pd.Series:
    """Compute Wilder's smoothed RSI."""
    delta = series.diff()
    gain = delta.clip(lower=0.0)
    loss = (-delta).clip(lower=0.0)
    avg_gain = gain.ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean()
    avg_loss = loss.ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean()
    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    rsi = 100.0 - (100.0 / (1.0 + rs))
    both_zero = (avg_gain == 0.0) & (avg_loss == 0.0)
    only_gain = (avg_gain > 0.0) & (avg_loss == 0.0)
    return rsi.where(~only_gain, 100.0).where(~both_zero, 50.0)


def rolling_percentile(series: pd.Series, window: int, min_periods: int) -> pd.Series:
    """Strictly causal rolling empirical percentile in [0.0, 1.0]."""
    arr = series.to_numpy(dtype=float)
    out = np.full(len(arr), np.nan)
    for idx in range(len(arr)):
        cur = arr[idx]
        if not np.isfinite(cur):
            continue
        start = max(0, idx - window + 1)
        win = arr[start : idx + 1]
        win = win[np.isfinite(win)]
        if len(win) < min_periods:
            continue
        out[idx] = float(np.mean(win <= cur))
    return pd.Series(out, index=series.index)


def lin_score(series: pd.Series, low: float, high: float, max_pts: float) -> pd.Series:
    """Piecewise-linear clamped score mapping [low, high] -> [0, max_pts]."""
    if low == high:
        return pd.Series(0.0, index=series.index)
    frac = (series - low) / (high - low)
    return frac.clip(lower=0.0, upper=1.0) * max_pts


def classify_level(score: float) -> str:
    """Map numeric 0-100 score to descriptive opportunity level."""
    if not math.isfinite(score):
        return "NEUTRAL"
    level = "NEUTRAL"
    for threshold, name, _ in LEVELS:
        if score >= threshold:
            level = name
    return level


def level_emoji(level: str) -> str:
    """Return display emoji for an opportunity level."""
    for _, name, emoji in LEVELS:
        if name == level:
            return emoji
    return "⚪"


def prepare_macro_features(wide: pd.DataFrame) -> pd.DataFrame:
    """Compute strictly causal ChinaBond yield, spread, and repo features."""
    if wide is None or wide.empty:
        return pd.DataFrame()

    df = wide.sort_values("date").reset_index(drop=True).copy()
    df["date"] = pd.to_datetime(df["date"])
    df["macro_date"] = df["date"]
    if "fdr007" in df.columns:
        df["repo_obs_date"] = df["date"].where(df["fdr007"].notna()).ffill(limit=5)
    else:
        df["repo_obs_date"] = pd.NaT

    for col in ("fdr007", "fr007", "tsy_y1", "tsy_y3", "tsy_y5", "tsy_y10", "tsy_y30", "mtn_y3", "mtn_y5"):
        if col in df.columns:
            df[col] = df[col].ffill(limit=5)

    df["fdr007_ma20"] = df["fdr007"].rolling(20, min_periods=10).mean()
    df["term_10_1_bps"] = (df["tsy_y10"] - df["tsy_y1"]) * 100.0
    df["credit_3y_bps"] = (df["mtn_y3"] - df["tsy_y3"]) * 100.0
    df["credit_5y_bps"] = (df["mtn_y5"] - df["tsy_y5"]) * 100.0

    df["term_10_1_pct_3y"] = rolling_percentile(df["term_10_1_bps"], 750, 200)
    df["credit_3y_pct_3y"] = rolling_percentile(df["credit_3y_bps"], 750, 200)
    df["credit_5y_pct_3y"] = rolling_percentile(df["credit_5y_bps"], 750, 200)

    for tenor in ("tsy_y1", "tsy_y3", "tsy_y5", "tsy_y10"):
        df[f"{tenor}_pct_3y"] = rolling_percentile(df[tenor], 750, 200)
        df[f"{tenor}_pct_1y"] = rolling_percentile(df[tenor], 250, 100)
        ma60 = df[tenor].rolling(60, min_periods=30).mean()
        df[f"{tenor}_vs_ma60_bps"] = (df[tenor] - ma60) * 100.0
        df[f"{tenor}_chg5_bps"] = (df[tenor] - df[tenor].shift(5)) * 100.0
        df[f"{tenor}_chg20_bps"] = (df[tenor] - df[tenor].shift(20)) * 100.0

    return df


def compute_scored_panel(
    bucket: str,
    nav_df: pd.DataFrame,
    macro_df: pd.DataFrame,
) -> pd.DataFrame:
    """Compute strictly point-in-time V2 scores and safety flags over a fund's NAV series."""
    if nav_df is None or nav_df.empty or macro_df is None or macro_df.empty:
        return pd.DataFrame()

    bmeta = get_bucket_meta(bucket)
    bt = bmeta.bench_tenor

    df = nav_df.sort_values("date").reset_index(drop=True).copy()
    df["date"] = pd.to_datetime(df["date"])
    df["nav_ret5_bps"] = (df["reinvested_nav"] / df["reinvested_nav"].shift(5) - 1.0) * 10000.0
    df["nav_rsi14"] = wilder_rsi(df["reinvested_nav"], 14)

    merged = pd.merge_asof(
        df,
        macro_df,
        on="date",
        direction="backward",
        tolerance=pd.Timedelta(days=5),
    )

    merged["bench_yield"] = merged[bt]
    merged["yield_3y_pct"] = merged[f"{bt}_pct_3y"]
    merged["yield_1y_pct"] = merged[f"{bt}_pct_1y"]
    merged["carry_bps"] = (merged["bench_yield"] - merged["fdr007_ma20"]) * 100.0
    merged["yield_vs_ma60_bps"] = merged[f"{bt}_vs_ma60_bps"]
    merged["yield_chg5_bps"] = merged[f"{bt}_chg5_bps"]
    merged["yield_chg20_bps"] = merged[f"{bt}_chg20_bps"]

    # Frozen V2 4-component additive score (total 100)
    merged["yield_3y_score"] = lin_score(merged["yield_3y_pct"], 0.10, 0.85, 25.0)
    merged["yield_1y_score"] = lin_score(merged["yield_1y_pct"], 0.15, 0.90, 15.0)
    merged["carry_score"] = lin_score(merged["carry_bps"], -15.0, 75.0, 20.0)
    merged["credit_spread_score"] = lin_score(merged["credit_3y_bps"], 20.0, 70.0, 15.0)
    merged["yield_ma60_score"] = lin_score(merged["yield_vs_ma60_bps"], -12.0, 20.0, 15.0)
    merged["stabilization_score"] = lin_score(merged["nav_ret5_bps"], -30.0, 5.0, 10.0)

    required_cols = (
        "yield_3y_pct",
        "yield_1y_pct",
        "carry_bps",
        "credit_3y_bps",
        "yield_vs_ma60_bps",
        "nav_ret5_bps",
    )
    has_all = merged[list(required_cols)].notna().all(axis=1)
    raw_sum = (
        merged["yield_3y_score"]
        + merged["yield_1y_score"]
        + merged["carry_score"]
        + merged["credit_spread_score"]
        + merged["yield_ma60_score"]
        + merged["stabilization_score"]
    )
    merged["score"] = raw_sum.where(has_all, np.nan)
    merged["raw_level"] = merged["score"].map(lambda s: classify_level(s) if pd.notna(s) else None)

    # Anti-knife gate: prevent STRONG/RARE while yield is surging or NAV is bleeding
    merged["knife_gate"] = (merged["yield_chg20_bps"] > 15.0) | (
        (merged["nav_ret5_bps"] < -20.0) & (merged["yield_chg5_bps"] > 2.0)
    )
    merged["knife_capped"] = merged["knife_gate"] & merged["raw_level"].isin(["STRONG", "RARE"])
    merged["effective_level"] = np.where(
        merged["knife_capped"],
        "MODERATE",
        merged["raw_level"],
    )

    # Low-noise tactical risk flags
    cond_overheat = (merged["yield_vs_ma60_bps"] <= -12.0) & (merged["nav_rsi14"] >= 70.0)
    cond_neg_carry = (
        (merged["yield_3y_pct"] <= 0.12)
        & (merged["carry_bps"] <= 0.0)
        & (merged["yield_vs_ma60_bps"] <= -8.0)
    )
    cond_tight_cs = (merged["credit_3y_bps"] <= 24.0) & (merged["yield_1y_pct"] <= 0.20)

    merged["risk_overheat"] = cond_overheat.fillna(False)
    merged["risk_neg_carry"] = cond_neg_carry.fillna(False)
    merged["risk_tight_cs"] = cond_tight_cs.fillna(False)
    merged["risk_flag"] = merged["risk_overheat"] | merged["risk_neg_carry"] | merged["risk_tight_cs"]

    return merged


def _build_risk_reasons(row: pd.Series) -> tuple[str, ...]:
    reasons: list[str] = []
    if bool(row.get("risk_overheat")):
        reasons.append("利率急下过热")
    if bool(row.get("risk_neg_carry")):
        reasons.append("低估负Carry追高")
    if bool(row.get("risk_tight_cs")):
        reasons.append("信用利差极度压缩")
    return tuple(reasons)


def extract_macro_overview(macro_df: pd.DataFrame) -> Optional[MacroOverview]:
    """Extract the latest ChinaBond & Repo overview from prepared macro features."""
    if macro_df is None or macro_df.empty:
        return None
    valid = macro_df[macro_df["tsy_y10"].notna()]
    if valid.empty:
        return None
    last = valid.iloc[-1]
    dt_val = last["date"]
    dt_str = dt_val.strftime("%Y-%m-%d") if hasattr(dt_val, "strftime") else str(dt_val)[:10]
    repo_dt_val = last.get("repo_obs_date")
    repo_dt_str: Optional[str] = None
    if repo_dt_val is not None and not pd.isna(repo_dt_val):
        repo_dt_str = repo_dt_val.strftime("%Y-%m-%d") if hasattr(repo_dt_val, "strftime") else str(repo_dt_val)[:10]
    return MacroOverview(
        date=dt_str,
        tsy_y1=_finite_or_none(last.get("tsy_y1")),
        tsy_y1_pct3y=_finite_or_none(last.get("tsy_y1_pct_3y")),
        tsy_y3=_finite_or_none(last.get("tsy_y3")),
        tsy_y3_pct3y=_finite_or_none(last.get("tsy_y3_pct_3y")),
        tsy_y5=_finite_or_none(last.get("tsy_y5")),
        tsy_y5_pct3y=_finite_or_none(last.get("tsy_y5_pct_3y")),
        tsy_y10=_finite_or_none(last.get("tsy_y10")),
        tsy_y10_pct3y=_finite_or_none(last.get("tsy_y10_pct_3y")),
        tsy_y30=_finite_or_none(last.get("tsy_y30")),
        fdr007=_finite_or_none(last.get("fdr007")),
        fdr007_ma20=_finite_or_none(last.get("fdr007_ma20")),
        credit_3y_bps=_finite_or_none(last.get("credit_3y_bps")),
        credit_3y_pct3y=_finite_or_none(last.get("credit_3y_pct_3y")),
        credit_5y_bps=_finite_or_none(last.get("credit_5y_bps")),
        credit_5y_pct3y=_finite_or_none(last.get("credit_5y_pct_3y")),
        repo_date=repo_dt_str,
    )


def evaluate_latest_snapshot(
    fund_code: str,
    fund_name: str,
    bucket: str,
    nav_df: pd.DataFrame,
    macro_df: pd.DataFrame,
    stock_pct: Optional[float] = None,
    preset_is_pure: Optional[bool] = None,
    expected_date: Optional[str] = None,
    prev_snapshot: Optional[dict[str, Any]] = None,
) -> BondSnapshot:
    """Evaluate the latest available trading day for a fund and return BondSnapshot."""
    panel = compute_scored_panel(bucket, nav_df, macro_df)
    if panel.empty:
        raise ValueError(f"无法计算 {fund_code} 评分：净值或中债数据为空")

    scored = panel[panel["score"].notna()]
    if scored.empty:
        raise ValueError(
            f"{fund_code} 历史样本不足以完成评分（需至少 200 个中债样本日及 6 个净值日）"
        )

    last = scored.iloc[-1]
    bmeta = get_bucket_meta(bucket)

    nav_dt = last["date"]
    nav_date_str = nav_dt.strftime("%Y-%m-%d") if hasattr(nav_dt, "strftime") else str(nav_dt)[:10]
    macro_dt = last.get("macro_date")
    if macro_dt is not None and not pd.isna(macro_dt):
        macro_date_str = macro_dt.strftime("%Y-%m-%d") if hasattr(macro_dt, "strftime") else str(macro_dt)[:10]
    else:
        macro_date_str = nav_date_str

    qualification, equity_warning = classify_fund_qualification(stock_pct, preset_is_pure=preset_is_pure)

    stale_list: list[str] = []
    if expected_date:
        if nav_date_str < expected_date:
            stale_list.append(f"基金净值仍停留在 {nav_date_str}（待更新至 {expected_date}）")
        if macro_date_str < expected_date:
            stale_list.append(f"中债曲线仍停留在 {macro_date_str}（待更新至 {expected_date}）")
    is_stale = bool(stale_list)

    score_val = round(float(last["score"]), 1)
    y3_s = round(float(last["yield_3y_score"]), 1)
    y1_s = round(float(last["yield_1y_score"]), 1)
    carry_s = round(float(last["carry_score"]), 1)
    cs_s = round(float(last["credit_spread_score"]), 1)
    ma60_s = round(float(last["yield_ma60_score"]), 1)
    stab_s = round(float(last["stabilization_score"]), 1)

    prev_score = None
    score_delta = None
    factor_deltas = None
    if prev_snapshot:
        breakdown = prev_snapshot.get("breakdown_json")
        if isinstance(breakdown, str):
            try:
                breakdown = json.loads(breakdown)
            except ValueError:
                breakdown = None
        raw_prev_score = prev_snapshot.get("score")
        if raw_prev_score is not None:
            prev_score = round(float(raw_prev_score), 1)
            score_delta = round(score_val - prev_score, 1)
        if isinstance(breakdown, dict):
            factor_deltas = {}
            for key, cur_val in (
                ("yield_3y_score", y3_s),
                ("yield_1y_score", y1_s),
                ("carry_score", carry_s),
                ("credit_spread_score", cs_s),
                ("yield_ma60_score", ma60_s),
                ("stabilization_score", stab_s),
            ):
                old_val = _finite_or_none(breakdown.get(key))
                if old_val is not None:
                    factor_deltas[key] = round(cur_val - old_val, 1)

    return BondSnapshot(
        fund_code=str(fund_code).strip(),
        fund_name=str(fund_name or fund_code).strip(),
        bucket=bmeta.bucket,
        bucket_label=bmeta.label,
        bench_tenor=bmeta.bench_tenor,
        tenor_label=bmeta.tenor_label,
        nav_date=nav_date_str,
        macro_date=macro_date_str,
        score=score_val,
        raw_level=str(last["raw_level"]),
        effective_level=str(last["effective_level"]),
        knife_capped=bool(last["knife_capped"]),
        risk_flag=bool(last["risk_flag"]),
        risk_reasons=_build_risk_reasons(last),
        equity_warning=equity_warning,
        yield_3y_score=y3_s,
        yield_1y_score=y1_s,
        carry_score=carry_s,
        credit_spread_score=cs_s,
        yield_ma60_score=ma60_s,
        stabilization_score=stab_s,
        bench_yield=_finite_or_none(last.get("bench_yield")),
        yield_3y_pct=_finite_or_none(last.get("yield_3y_pct")),
        yield_1y_pct=_finite_or_none(last.get("yield_1y_pct")),
        fdr007_ma20=_finite_or_none(last.get("fdr007_ma20")),
        carry_bps=_finite_or_none(last.get("carry_bps")),
        credit_3y_bps=_finite_or_none(last.get("credit_3y_bps")),
        yield_vs_ma60_bps=_finite_or_none(last.get("yield_vs_ma60_bps")),
        yield_chg5_bps=_finite_or_none(last.get("yield_chg5_bps")),
        yield_chg20_bps=_finite_or_none(last.get("yield_chg20_bps")),
        nav_ret5_bps=_finite_or_none(last.get("nav_ret5_bps")),
        nav_rsi14=_finite_or_none(last.get("nav_rsi14")),
        unit_nav=_finite_or_none(last.get("unit_nav")),
        reinv_nav=_finite_or_none(last.get("reinvested_nav")),
        prev_score=prev_score,
        score_delta=score_delta,
        factor_deltas=factor_deltas,
        qualification=qualification,
        is_stale=is_stale,
        stale_reasons=tuple(stale_list),
    )
