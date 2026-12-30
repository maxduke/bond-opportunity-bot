"""Frozen V2 point-in-time bond scoring engine (Single Source of Truth)."""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from typing import Any, Optional

import numpy as np
import pandas as pd

from .config import REPO_CACHE_MAX_AGE_DAYS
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
PURE_BOND_TYPES = {"债券型-长债", "债券型-中短债", "债券型-短债", "债券型-纯债", "指数型-固收"}


def classify_fund_qualification(
    stock_pct: Optional[float],
    preset_is_pure: Optional[bool] = None,
    *,
    fund_type: Optional[str] = None,
) -> tuple[str, Optional[str]]:
    """Use the fund's mandate and direct stock exposure for entry eligibility."""
    if stock_pct is not None and math.isfinite(stock_pct) and stock_pct > EQUITY_WARNING_PCT:
        return (
            QUAL_EQUITY_HYBRID,
            f"含权提示：最新披露股票仓位 {stock_pct:.1f}%，不参与纯债入场提醒",
        )

    fund_type = (fund_type or "").strip()
    verified_type = fund_type in PURE_BOND_TYPES or (
        preset_is_pure is True and fund_type in ("", "债券型-混合一级")
    )
    if preset_is_pure is False or fund_type.startswith(("FOF", "混合型", "股票型", "债券型-混合二级", "债券型-可转债")):
        return (
            QUAL_EQUITY_HYBRID,
            f"资格提示：{fund_type or '该预设'}不适用纯债入场提醒",
        )
    if not verified_type or stock_pct is None or not math.isfinite(stock_pct):
        return (QUAL_UNVERIFIED, "资格待确认：基金类型或最新股票仓位披露不足，暂不参与纯债入场提醒")
    return (QUAL_PURE_BOND, None)


def is_opportunity_eligible(
    score: float,
    effective_level: str,
    min_score: float,
    qualification: str = QUAL_PURE_BOND,
    is_stale: bool = False,
    risk_flag: bool = False,
) -> bool:
    """Single source of truth for pure-bond threshold eligibility across runtime & backtest."""
    if risk_flag or is_stale or qualification != QUAL_PURE_BOND:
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

    def eligible(self, min_score: float) -> bool:
        return is_opportunity_eligible(
            self.score, self.effective_level, min_score, qualification=self.qualification,
            is_stale=self.is_stale, risk_flag=self.risk_flag or self.knife_capped,
        )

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
    df["repo_obs_date"] = df["date"].where(df["fdr007"].notna()).ffill()
    for col in ("tsy_y1", "tsy_y3", "tsy_y5", "tsy_y10", "tsy_y30", "mtn_y3", "mtn_y5"):
        if col not in df:
            continue
        df[f"{col}_obs_date"] = df["date"].where(df[col].notna()).ffill(limit=5)
        df[col] = df[col].ffill(limit=5)
    df["fdr007"] = df["fdr007"].ffill(limit=5)
    if "fr007" in df:
        df["fr007"] = df["fr007"].ffill(limit=5)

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
    curve_dates = [f"{bt}_obs_date", "tsy_y3_obs_date", "mtn_y3_obs_date"]
    merged["macro_date"] = merged[curve_dates].min(axis=1, skipna=False)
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
    merged["knife_gate"] = knife_gate(
        merged["yield_chg20_bps"], merged["yield_chg5_bps"], merged["nav_ret5_bps"]
    )
    merged["knife_capped"] = merged["knife_gate"] & merged["raw_level"].isin(["STRONG", "RARE"])
    merged["effective_level"] = np.where(
        merged["knife_capped"],
        "MODERATE",
        merged["raw_level"],
    )

    for name, condition in risk_conditions(merged).items():
        merged[name] = condition.fillna(False)
    merged["risk_flag"] = merged["risk_overheat"] | merged["risk_neg_carry"] | merged["risk_tight_cs"]

    return merged


def knife_gate(change20, change5, nav5):
    """Apply the same gate to scalar observations and historical series."""
    return (change20 > 15.0) | ((nav5 < -20.0) & (change5 > 2.0))


def snapshot_knife_gate(data: dict) -> bool:
    """Older snapshots persisted the cap only for STRONG and RARE scores."""
    return bool(data.get("knife_capped") or knife_gate(
        data.get("yield_chg20_bps") or 0, data.get("yield_chg5_bps") or 0,
        data.get("nav_ret5_bps") or 0,
    ))


def risk_conditions(row):
    """Same conditions for the historical panel and one intraday observation."""
    return {
        "risk_overheat": (row["yield_vs_ma60_bps"] <= -12.0) & (row["nav_rsi14"] >= 70.0),
        "risk_neg_carry": (
            (row["yield_3y_pct"] <= 0.12)
            & (row["carry_bps"] <= 0.0)
            & (row["yield_vs_ma60_bps"] <= -8.0)
        ),
        "risk_tight_cs": (row["credit_3y_bps"] <= 24.0) & (row["yield_1y_pct"] <= 0.20),
    }


def risk_reasons(row: pd.Series | dict) -> tuple[str, ...]:
    reasons: list[str] = []
    if bool(row.get("risk_overheat")):
        reasons.append("利率急下过热")
    if bool(row.get("risk_neg_carry")):
        reasons.append("低估负Carry追高")
    if bool(row.get("risk_tight_cs")):
        reasons.append("信用利差极度压缩")
    if row.get("knife_gate"):
        reasons.append("防接飞刀")
    return tuple(reasons)


def extract_macro_overview(macro_df: pd.DataFrame) -> Optional[MacroOverview]:
    """Extract the latest ChinaBond & Repo overview from prepared macro features."""
    if macro_df is None or macro_df.empty:
        return None
    valid = macro_df[macro_df["tsy_y10_obs_date"] == macro_df["date"]]
    if valid.empty:
        return None
    last = valid.iloc[-1]
    dt_val = last["date"]
    dt_str = dt_val.strftime("%Y-%m-%d") if hasattr(dt_val, "strftime") else str(dt_val)[:10]
    repo_dt_val = last.get("repo_obs_date")
    repo_dt_str: Optional[str] = None
    if repo_dt_val is not None and not pd.isna(repo_dt_val):
        repo_dt_str = repo_dt_val.strftime("%Y-%m-%d") if hasattr(repo_dt_val, "strftime") else str(repo_dt_val)[:10]
    repo_usable = repo_dt_str is not None and (dt_val - repo_dt_val).days <= REPO_CACHE_MAX_AGE_DAYS

    def observed(value: str, *series: str) -> Optional[float]:
        return _finite_or_none(last[value]) if all(last.get(f"{key}_obs_date") == dt_val for key in series) else None

    return MacroOverview(
        date=dt_str,
        tsy_y1=observed("tsy_y1", "tsy_y1"),
        tsy_y1_pct3y=observed("tsy_y1_pct_3y", "tsy_y1"),
        tsy_y3=observed("tsy_y3", "tsy_y3"),
        tsy_y3_pct3y=observed("tsy_y3_pct_3y", "tsy_y3"),
        tsy_y5=observed("tsy_y5", "tsy_y5"),
        tsy_y5_pct3y=observed("tsy_y5_pct_3y", "tsy_y5"),
        tsy_y10=_finite_or_none(last["tsy_y10"]),
        tsy_y10_pct3y=_finite_or_none(last["tsy_y10_pct_3y"]),
        tsy_y30=observed("tsy_y30", "tsy_y30"),
        fdr007=_finite_or_none(last.get("fdr007")) if repo_usable else None,
        fdr007_ma20=_finite_or_none(last.get("fdr007_ma20")) if repo_usable else None,
        credit_3y_bps=observed("credit_3y_bps", "mtn_y3", "tsy_y3"),
        credit_3y_pct3y=observed("credit_3y_pct_3y", "mtn_y3", "tsy_y3"),
        credit_5y_bps=observed("credit_5y_bps", "mtn_y5", "tsy_y5"),
        credit_5y_pct3y=observed("credit_5y_pct_3y", "mtn_y5", "tsy_y5"),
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
    *,
    fund_type: Optional[str] = None,
) -> BondSnapshot:
    """Evaluate the latest available trading day for a fund and return BondSnapshot."""
    panel = compute_scored_panel(bucket, nav_df, macro_df)
    if panel.empty:
        raise ValueError(f"无法计算 {fund_code} 评分：净值或中债数据为空")

    repo_age = (panel["date"] - panel["repo_obs_date"]).dt.days
    scored = panel[panel["score"].notna() & (repo_age <= REPO_CACHE_MAX_AGE_DAYS)]
    if scored.empty:
        raise ValueError(
            f"{fund_code} 历史样本不足以完成评分（需至少 200 个中债样本日及 6 个净值日）"
        )

    last = scored.iloc[-1]
    bmeta = get_bucket_meta(bucket)

    nav_dt = last["date"]
    nav_date_str = nav_dt.strftime("%Y-%m-%d") if hasattr(nav_dt, "strftime") else str(nav_dt)[:10]
    raw_nav_dt = pd.to_datetime(nav_df["date"]).max()
    raw_nav_date_str = raw_nav_dt.strftime("%Y-%m-%d") if hasattr(raw_nav_dt, "strftime") else str(raw_nav_dt)[:10]
    fell_back = raw_nav_date_str > nav_date_str
    macro_date_str = last["macro_date"].strftime("%Y-%m-%d")
    qualification, equity_warning = classify_fund_qualification(stock_pct, preset_is_pure, fund_type=fund_type)

    curve_cols = [f"{bmeta.bench_tenor}_obs_date", "tsy_y3_obs_date", "mtn_y3_obs_date"]
    avail_curve_dates = macro_df[curve_cols].min(axis=1, skipna=False).dropna()
    avail_macro_date_str = (
        avail_curve_dates.max().strftime("%Y-%m-%d")
        if not avail_curve_dates.empty
        else macro_date_str
    )
    avail_repo_dates = macro_df["repo_obs_date"].dropna()
    avail_repo_dt = avail_repo_dates.max() if not avail_repo_dates.empty else pd.NaT

    stale_list: list[str] = []
    if expected_date:
        if raw_nav_date_str < expected_date:
            stale_list.append(f"基金净值仍停留在 {raw_nav_date_str}（待更新至 {expected_date}）")
        if avail_macro_date_str < expected_date:
            stale_list.append(f"中债收益率曲线仍停留在 {avail_macro_date_str}（待更新至 {expected_date}）")
        elif macro_date_str < nav_date_str:
            stale_list.append(f"对应交易日中债曲线停留在 {macro_date_str}（滞后于净值日 {nav_date_str}）")

    if fell_back:
        latest_row = panel.iloc[-1]
        missing_inputs: list[str] = []
        latest_repo_dt = latest_row.get("repo_obs_date")
        latest_repo_age = (
            (latest_row["date"] - latest_repo_dt).days if pd.notna(latest_repo_dt) else None
        )
        if (
            pd.isna(latest_row.get("fdr007_ma20"))
            or latest_repo_age is None
            or latest_repo_age > REPO_CACHE_MAX_AGE_DAYS
        ):
            missing_inputs.append("资金利率(FDR007)历史样本不足或已过期")
        if (
            pd.isna(latest_row.get("yield_3y_pct"))
            or pd.isna(latest_row.get("yield_1y_pct"))
            or pd.isna(latest_row.get("yield_vs_ma60_bps"))
        ):
            missing_inputs.append(f"{bmeta.tenor_label}历史收益率样本不足")
        if pd.isna(latest_row.get("credit_3y_bps")):
            missing_inputs.append("AAA 3Y信用利差缺失")
        if pd.isna(latest_row.get("nav_ret5_bps")):
            missing_inputs.append("近5日基金净值样本不足")
        stale_list.append(
            f"{raw_nav_date_str} 净值已更新但缺少评分输入（{'、'.join(missing_inputs) or '历史样本不足'}），"
            f"暂回退至 {nav_date_str}"
        )
    else:
        effective_repo_dt = (
            avail_repo_dt if (expected_date and raw_nav_date_str < expected_date) else last["repo_obs_date"]
        )
        if pd.isna(effective_repo_dt):
            stale_list.append("缺少可用资金利率(FDR007)数据")
        elif (pd.Timestamp(expected_date or nav_date_str) - effective_repo_dt).days > REPO_CACHE_MAX_AGE_DAYS:
            stale_list.append(
                f"资金利率(FDR007)最近观测为 {effective_repo_dt.date()}，已超过 {REPO_CACHE_MAX_AGE_DAYS} 天"
            )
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
    cur_factors = (
        ("yield_3y_score", y3_s),
        ("yield_1y_score", y1_s),
        ("carry_score", carry_s),
        ("credit_spread_score", cs_s),
        ("yield_ma60_score", ma60_s),
        ("stabilization_score", stab_s),
    )
    if fell_back:
        pass
    elif prev_snapshot is not None and prev_snapshot.get("nav_date") is None:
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
            for key, cur_val in cur_factors:
                old_val = _finite_or_none(breakdown.get(key))
                if old_val is not None:
                    factor_deltas[key] = round(cur_val - old_val, 1)
    else:
        last_pos = int(panel.index.get_loc(scored.index[-1]))
        if last_pos >= 1:
            prev_row = panel.iloc[last_pos - 1]
            prev_repo_dt = prev_row.get("repo_obs_date")
            prev_valid = (
                pd.notna(prev_row.get("score"))
                and pd.notna(prev_repo_dt)
                and (prev_row["date"] - prev_repo_dt).days <= REPO_CACHE_MAX_AGE_DAYS
            )
            raw_prev = _finite_or_none(prev_row.get("score")) if prev_valid else None
            if raw_prev is not None:
                prev_score = round(raw_prev, 1)
                score_delta = round(score_val - prev_score, 1)
                factor_deltas = {}
                for key, cur_val in cur_factors:
                    old_val = _finite_or_none(prev_row.get(key))
                    if old_val is not None:
                        factor_deltas[key] = round(cur_val - round(old_val, 1), 1)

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
        risk_flag=bool(last["risk_flag"] or last["knife_gate"]),
        risk_reasons=risk_reasons(last),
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
