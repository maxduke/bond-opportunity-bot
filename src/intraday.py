"""Read-only pre-cutoff market review using the previous session's official scores."""
from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import date, datetime, time, timedelta

import pandas as pd
import requests

from .bond_data import fetch_fdr007, load_yield_wide
from .market import SHANGHAI_TZ
from .presets import get_bucket_meta
from .scoring import knife_gate, prepare_macro_features, risk_conditions, risk_reasons

CFETS = "https://www.chinamoney.com.cn/ags/ms/cm-u-bk-currency/RtimeYldCurv"
CURVES = {"tsy": "100101", "mtn": "270101", "cdb": "230101"}


def parse_curve(payload: dict, day: date, at: time) -> tuple[datetime, dict[int, float]]:
    curve = payload["data"]
    stamp = datetime.fromisoformat(f"{curve['date']}T{curve['time']}")
    if stamp.date() != day or stamp.time() > at:
        raise ValueError(f"曲线日期或时间不符 {stamp}")
    # Each term can have both a benchmark security and an interpolated point.
    values = {
        int(float(x[3])): float(x[6])
        for x in curve["data"]
        if x[6] not in ("", None) and float(x[3]) in (1, 3, 5, 10)
    }
    if not all(math.isfinite(v) for v in values.values()):
        raise ValueError("曲线数值无效")
    return stamp, values


def intraday_features(
    wide: pd.DataFrame, day: date, prev: date, curves: dict, funding: float,
) -> pd.DataFrame:
    history = wide[wide.date < pd.Timestamp(day)]
    if history.empty or history.date.max().date() != prev:
        raise ValueError(f"缺少 {prev} 日终曲线")
    row = {"date": pd.Timestamp(day), "fdr007": funding}
    for key, tenors in (("tsy", (1, 3, 5, 10)), ("mtn", (3,))):
        for tenor in tenors:
            if tenor not in curves[key]["yields"]:
                raise ValueError(f"{key} 缺少 {tenor} 年曲线点")
            row[f"{key}_y{tenor}"] = curves[key]["yields"][tenor]
    return prepare_macro_features(pd.concat([history, pd.DataFrame([row])], ignore_index=True))


@dataclass(frozen=True)
class IntradayMarket:
    treasury_time: datetime
    credit_time: datetime
    previous: pd.Series
    current: pd.Series

    def fresh_at(self, now: datetime) -> bool:
        return all(
            timedelta(0) <= now - t <= timedelta(minutes=30)
            for t in (self.treasury_time, self.credit_time)
        )

    def risks(self, bucket: str, rsi: float | None, nav5: float | None = None) -> tuple[str, ...]:
        tenor = get_bucket_meta(bucket).bench_tenor
        row = self.current
        flags = risk_conditions({
            "yield_vs_ma60_bps": row[f"{tenor}_vs_ma60_bps"],
            "nav_rsi14": rsi if rsi is not None else math.nan,
            "yield_3y_pct": row[f"{tenor}_pct_3y"],
            "yield_1y_pct": row[f"{tenor}_pct_1y"],
            "carry_bps": (row[tenor] - row["fdr007_ma20"]) * 100,
            "credit_3y_bps": row["credit_3y_bps"],
        })
        flags["knife_gate"] = knife_gate(
            row[f"{tenor}_chg20_bps"], row[f"{tenor}_chg5_bps"], nav5 if nav5 is not None else math.nan,
        )
        return risk_reasons(flags)


def fetch_intraday_market(conn, day: date, prev: date) -> IntradayMarket:
    curves = {}
    times = {}
    for key in ("tsy", "mtn"):
        response = requests.get(CFETS, params={
            "lang": "CN", "bondType": CURVES[key], "qttndate": "", "qttntime": "",
        }, timeout=6)
        response.raise_for_status()
        stamp, values = parse_curve(response.json(), day, datetime.now(SHANGHAI_TZ).time())
        times[key] = stamp.replace(tzinfo=SHANGHAI_TZ)
        curves[key] = {"yields": values}

    macro = intraday_features(load_yield_wide(conn), day, prev, curves, fetch_fdr007(day))
    previous, current = macro.iloc[-2], macro.iloc[-1]
    for tenor in ("tsy_y1", "tsy_y3", "tsy_y5", "tsy_y10"):
        required = (f"{tenor}_pct_3y", f"{tenor}_pct_1y", f"{tenor}_vs_ma60_bps",
                    f"{tenor}_chg5_bps", f"{tenor}_chg20_bps")
        if previous[f"{tenor}_obs_date"] != previous["date"] or current[list(required)].isna().any():
            raise ValueError(f"{tenor} 历史曲线不完整")
    if pd.isna(current["fdr007_ma20"]):
        raise ValueError("资金利率历史不足")
    return IntradayMarket(times["tsy"], times["mtn"], previous, current)


@dataclass(frozen=True)
class Review:
    rule_id: int
    name: str
    bucket: str
    score: float
    eligible: bool
    risks: tuple[str, ...]
    new_risks: tuple[str, ...]
    missing_rsi: bool = False
