#!/usr/bin/env python3
"""Research only: capture pre-cutoff inputs, then compare frozen scores with daily closes."""
from __future__ import annotations

import argparse
import json
import math
import re
import sys
from datetime import date, datetime, time, timedelta
from pathlib import Path

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src import bond_data as data
from src.intraday import CFETS, CURVES, intraday_features, parse_curve
from src.market import SHANGHAI_TZ, is_trading_day
from src.presets import BOND_PRESETS, DEFAULT_IMPORT_PRESETS
from src.scoring import evaluate_latest_snapshot, is_opportunity_eligible, prepare_macro_features

STORE = ROOT / "data" / "intraday"
FUTURES = ("TS", "TF", "T", "TL")


def now():
    return datetime.now(SHANGHAI_TZ)


def write(path, payload):
    with path.open("x", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2, allow_nan=False)


def previous_day(day):
    while True:
        day -= timedelta(days=1)
        trading = is_trading_day(day)
        if trading is None:
            raise ValueError(f"交易日历未覆盖 {day}")
        if trading:
            return day


def parse_futures(text, day, at):
    quotes = {}
    for code, raw in re.findall(r'nf_(\w+)="([^"]+)"', text):
        fields = raw.split(",")
        stamp = datetime.fromisoformat(f"{fields[36]}T{fields[37]}")
        if stamp.date() != day or stamp.time() > at:
            continue
        price = float(fields[3])
        if 0 < price < math.inf:
            quotes[code] = dict(time=fields[37], price=price)
    return quotes


def collect(folder, day, at, contract):
    live = at is None
    result = {"curves": {}, "futures": {}, "errors": {}}
    for key, bond in CURVES.items():
        try:
            params = dict(lang="CN", bondType=bond, qttndate="" if live else day.isoformat(),
                          qttntime="" if live else at.strftime("%H:%M"))
            r = requests.get(CFETS, params=params, timeout=6)
            received = now()
            (folder / f"{key}.json").write_bytes(r.content)
            r.raise_for_status()
            stamp, values = parse_curve(r.json(), day, at or received.time())
            age = received.replace(tzinfo=None) - stamp
            result["curves"][key] = dict(
                received=received.isoformat(), time=stamp.isoformat(), yields=values,
                lag_min=int(age.total_seconds() // 60) if live else None,
            )
        except (requests.RequestException, ValueError, KeyError, TypeError, IndexError) as exc:
            result["errors"][key] = str(exc)
    if contract:
        try:
            symbols = ",".join(f"nf_{s}{contract}" for s in FUTURES)
            r = requests.get("https://hq.sinajs.cn/list=" + symbols,
                             headers={"Referer": "https://finance.sina.com.cn/"}, timeout=6)
            received = now()
            (folder / "sina.txt").write_bytes(r.content)
            r.raise_for_status()
            result["futures_received"] = received.isoformat()
            result["futures"] = parse_futures(r.content.decode("gb18030"), day, received.time())
            for quote in result["futures"].values():
                stamp = datetime.combine(day, time.fromisoformat(quote["time"]), SHANGHAI_TZ)
                quote["lag_seconds"] = int((received - stamp).total_seconds())
            if len(result["futures"]) != len(FUTURES):
                result["errors"]["futures"] = "期货报价不完整或日期不符"
        except (requests.RequestException, ValueError, IndexError) as exc:
            result["errors"]["futures"] = str(exc)
    return result


def score(code, nav, macro, day, nav_day):
    # Only change the join key on a private copy. Never append a zero-return NAV.
    history = nav[nav.date <= pd.Timestamp(nav_day)].copy()
    if history.empty or history.date.iloc[-1].date() != nav_day:
        raise ValueError(f"缺少 {nav_day} 净值")
    history.loc[history.index[-1], "date"] = pd.Timestamp(day)
    preset = BOND_PRESETS[code]
    snap = evaluate_latest_snapshot(code, preset.name, preset.bucket, history, macro,
                                    expected_date=day.isoformat())
    if snap.is_stale:
        raise ValueError("、".join(snap.stale_reasons))
    return dict(nav_date=str(nav_day), score=snap.score, risk=bool(snap.risk_flag),
                hit=is_opportunity_eligible(snap.score, snap.effective_level, 60))


def scores(db, day, nav_day, macro):
    rows, errors = {}, {}
    for code in DEFAULT_IMPORT_PRESETS:
        try:
            data.fetch_and_cache_fund(db, code, required_date=str(nav_day))
            rows[code] = score(code, data.load_fund_nav(db, code), macro, day, nav_day)
        except (ValueError, RuntimeError, requests.RequestException) as exc:
            errors[code] = str(exc)
    return rows, errors


def capture(db, day, at, contract):
    started = now()
    mode = "replay" if at else "live"
    if not at and (day != started.date() or not time(9, 30) <= started.time() < time(15)):
        raise ValueError("实采仅限当日 09:30 至 15:00 前")
    folder = STORE / mode / str(day) / started.strftime("%Y%m%d-%H%M%S-%f")
    folder.mkdir(parents=True)
    sample = collect(folder, day, at, contract)
    sample.update(day=str(day), mode=mode, requested=str(at or started.time()), started=started.isoformat())
    write(folder / "inputs.json", sample)
    print(folder, sample["errors"])
    print("曲线时间", {k: v["time"] for k, v in sample["curves"].items()})
    if any(k not in sample["curves"] for k in ("tsy", "mtn")):
        raise ValueError("国债或中票曲线缺失，跳过评分")
    prev = previous_day(day)
    data.ensure_macro_fresh(db, ttl_hours=0, required_date=str(day))
    funding = db.execute("SELECT fdr007 FROM repo_rates WHERE date=?", (str(day),)).fetchone()
    if not funding or funding[0] is None or not math.isfinite(funding[0]):
        raise ValueError(f"缺少 {day} FDR007")
    macro = intraday_features(data.load_yield_wide(db), day, prev, sample["curves"], funding[0])
    rows, errors = scores(db, day, prev, macro)
    finished = now()
    if not at and (finished.date() != day or finished.time() >= time(15)):
        raise ValueError("试算完成时已过申购截止时间，仅保留原始响应")
    frozen = dict(fdr007=funding[0], finished=finished.isoformat(), rows=rows, errors=errors)
    write(folder / "estimate.json", frozen)
    print({code: row["score"] for code, row in rows.items()}, errors)


def comparison(estimates, closes):
    rows = {}
    for code in sorted(estimates.keys() & closes.keys()):
        a, b = estimates[code], closes[code]
        rows[code] = dict(estimate=a["score"], close=b["score"],
                          error=round(a["score"] - b["score"], 1),
                          false_hit=a["hit"] and not b["hit"],
                          missed=b["hit"] and not a["hit"], risk_match=a["risk"] == b["risk"])
    return rows


def summarize(rows):
    if not rows:
        return {"n": 0}
    errors = [abs(r["error"]) for r in rows]
    return dict(n=len(rows), mae=round(sum(errors) / len(rows), 3), max_error=max(errors),
                false_hits=sum(r["false_hit"] for r in rows), misses=sum(r["missed"] for r in rows),
                risk_agreement=round(sum(r["risk_match"] for r in rows) / len(rows), 4))


def futures_check(prior, sample, close):
    """Compare recent futures moves with the gap from observed yield to close."""
    checks = {}
    for code, quote in sample["futures"].items():
        tenor = {"TF": 5, "T": 10}.get(code[:-4])
        if not tenor or code not in prior or quote["time"] <= prior[code]["time"]:
            continue
        move = round(quote["price"] - prior[code]["price"], 4)
        col = f"tsy_y{tenor}"
        if close[col + "_obs_date"] != close["date"]:
            continue
        gap = round((float(close[col]) - sample["curves"]["tsy"]["yields"][str(tenor)]) * 100, 3)
        checks[code] = dict(price_change=move, gap_bp=gap,
                            inverse_direction=move * gap < 0 if move and gap else None)
    return checks


def compare(db, day, mode):
    folders = sorted((STORE / mode / str(day)).glob("*/estimate.json"))
    if not folders:
        raise ValueError(f"{mode} {day} 无已保存试算")
    data.ensure_macro_fresh(db, ttl_hours=0, required_date=str(day))
    wide = data.load_yield_wide(db)
    macro = prepare_macro_features(wide[wide.date <= pd.Timestamp(day)])
    closes, errors = scores(db, day, day, macro)
    prior = {}
    for path in folders:
        sample = json.loads((path.parent / "inputs.json").read_text())
        direction = futures_check(prior, sample, macro.iloc[-1]) if macro.date.max().date() == day else {}
        prior = sample["futures"]
        estimates = json.loads(path.read_text())["rows"]
        rows = comparison(estimates, closes)
        report = dict(summary=summarize(list(rows.values())), rows=rows, errors=errors, close=closes, futures=direction)
        write(path.parent / now().strftime("compare-%Y%m%d-%H%M%S-%f.json"), report)
        print(path.parent.name, report["summary"], errors, direction)


def report(mode, at):
    """Use the first completed capture per day/minute and its latest comparison."""
    by_day = {}
    for path in sorted((STORE / mode).glob("*/*/estimate.json")):
        sample = json.loads((path.parent / "inputs.json").read_text())
        if sample["requested"][:5] != at.strftime("%H:%M") or sample["day"] in by_day:
            continue
        comparisons = sorted(path.parent.glob("compare-*.json"))
        if comparisons:
            by_day[sample["day"]] = json.loads(comparisons[-1].read_text())
    rows = [r for item in by_day.values() for r in item["rows"].values()]
    print(mode, at.strftime("%H:%M"), len(by_day), "个对照日", summarize(rows))
    print("估算 58–62 分", summarize([r for r in rows if 58 <= r["estimate"] <= 62]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    live = sub.add_parser("capture", help="当日盘中实采")
    live.add_argument("--contract", help="期货合约年月，如 2703")
    replay = sub.add_parser("replay", help="事后历史回放，单独存放")
    replay.add_argument("day", type=date.fromisoformat)
    replay.add_argument("--at", type=time.fromisoformat, default=time(14, 50))
    check = sub.add_parser("compare", help="用日终数据比对已冻结的试算")
    check.add_argument("--day", type=date.fromisoformat, default=now().date())
    check.add_argument("--mode", choices=["live", "replay"], default="live")
    stats = sub.add_parser("report", help="按采样分钟汇总已有对照，无网络请求")
    stats.add_argument("--mode", choices=["live", "replay"], default="live")
    stats.add_argument("--at", type=time.fromisoformat, default=time(14, 50))
    args = parser.parse_args()
    if args.action == "report":
        report(args.mode, args.at)
        return
    day = getattr(args, "day", now().date())
    if args.action == "replay" and (
        args.at.tzinfo or not time(9, 30) <= args.at < time(15)
        or datetime.combine(day, args.at, SHANGHAI_TZ) > now()
    ):
        parser.error("回放时间应在已过去的盘中时段")
    if day > now().date() or is_trading_day(day) is not True:
        parser.error(f"{day} 未确认是已到达的交易日")
    contract = getattr(args, "contract", None)
    if contract and not re.fullmatch(r"\d{2}(03|06|09|12)", contract):
        parser.error("请指定季度合约年月，如 2703")
    db = data.init_db(STORE / "research.db")
    try:
        if args.action == "compare":
            compare(db, day, args.mode)
        else:
            capture(db, day, getattr(args, "at", None), contract)
    finally:
        db.close()


if __name__ == "__main__":
    main()
