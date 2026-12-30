"""Data fetching, reinvested NAV reconstruction, incremental TTL caching, and DB loaders."""

from __future__ import annotations

import asyncio
import json
import logging
import math
import re
import sqlite3
import time
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any, Callable, Optional
from zoneinfo import ZoneInfo

import akshare as ak
import pandas as pd
import requests

from .config import (
    AKSHARE_CALL_TIMEOUT_SECONDS,
    DATA_CACHE_TTL_HOURS,
    FETCH_RETRY_ATTEMPTS,
    FETCH_RETRY_DELAY_SECONDS,
    MACRO_BACKFILL_YEARS,
    REPO_CACHE_MAX_AGE_DAYS,
)
from .database import db_lock, db_transaction, get_fetch_meta, init_schema, set_fetch_meta

_ORIG_SESSION_REQUEST = requests.Session.request
_TIMEOUT_PATCHED = False


def install_default_requests_timeout(timeout_seconds: float = AKSHARE_CALL_TIMEOUT_SECONDS) -> None:
    """Ensure all requests.Session calls (including AKShare) carry an explicit timeout."""
    global _TIMEOUT_PATCHED
    if _TIMEOUT_PATCHED:
        return

    default_tuple = (min(10.0, float(timeout_seconds)), float(timeout_seconds))

    def _wrapped_request(self, method, url, *args, **kwargs):
        if kwargs.get("timeout") is None:
            kwargs["timeout"] = default_tuple
        return _ORIG_SESSION_REQUEST(self, method, url, *args, **kwargs)

    requests.Session.request = _wrapped_request  # type: ignore[method-assign]
    _TIMEOUT_PATCHED = True


install_default_requests_timeout()

logger = logging.getLogger(__name__)

SHANGHAI_TZ = ZoneInfo("Asia/Shanghai")
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DB_PATH = PROJECT_ROOT / "data" / "research_cache.db"

USER_FUNDS: tuple[str, ...] = (
    "004155",  # 中信保诚至泰中短债A
    "007194",  # 长城短债A
    "001235",  # 中银国有企业债A
    "007562",  # 景顺长城景泰纯利债券A
    "015736",  # 长盛盛裕纯债D
    "020082",  # 易方达信用债债券D
    "007097",  # 汇添富中债1-3年国开债A
    "110008",  # 易方达稳健收益债券B (二级债/含权对照)
    "006484",  # 广发中债1-3年国开债指数A
    "400030",  # 东方添益债券
)

EXTRA_FUNDS: tuple[str, ...] = (
    "003102",  # 长盛盛裕纯债A (015736 长历史代理)
    "000032",  # 易方达信用债A (020082 长历史代理)
    "003376",  # 广发中债7-10年国开债指数A (长久期利率债参照)
)

ALL_TARGET_FUNDS: tuple[str, ...] = USER_FUNDS + EXTRA_FUNDS

CHINABOND_CURVES = (
    "中债国债收益率曲线",
    "中债中短期票据收益率曲线(AAA)",
    "中债商业银行普通债收益率曲线(AAA)",
)

_MACRO_REFRESH_LOCKS: dict[int, asyncio.Lock] = {}
_FUND_REFRESH_LOCKS: dict[int, asyncio.Lock] = {}
_ACTIVE_REFRESHES: set[asyncio.Task] = set()


def _as_float(value: Any) -> Optional[float]:
    if value is None or isinstance(value, bool):
        return None
    try:
        if pd.isna(value):
            return None
        num = float(value)
    except (TypeError, ValueError):
        return None
    return num if math.isfinite(num) else None


def _ms_to_shanghai_date(ms: Any) -> Optional[str]:
    num = _as_float(ms)
    if num is None:
        return None
    dt = datetime.fromtimestamp(num / 1000.0, tz=SHANGHAI_TZ)
    return dt.date().isoformat()


def init_db(db_path: Path = DEFAULT_DB_PATH) -> sqlite3.Connection:
    """Create SQLite schema if needed and return an open connection (research helper)."""
    db_path = Path(db_path)
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path), check_same_thread=False)
    conn.row_factory = sqlite3.Row
    init_schema(conn)
    return conn


def _iter_date_chunks(start_dt: date, end_dt: date, max_days: int) -> list[tuple[date, date]]:
    chunks: list[tuple[date, date]] = []
    cur = start_dt
    while cur <= end_dt:
        chunk_end = min(end_dt, cur + timedelta(days=max_days - 1))
        chunks.append((cur, chunk_end))
        cur = chunk_end + timedelta(days=1)
    return chunks


def _call_with_retries(
    func: Callable[[], Any],
    description: str,
    attempts: Optional[int] = None,
    delay_seconds: Optional[float] = None,
) -> Any:
    max_attempts = FETCH_RETRY_ATTEMPTS if attempts is None else attempts
    wait_sec = FETCH_RETRY_DELAY_SECONDS if delay_seconds is None else delay_seconds
    last_exc: Optional[Exception] = None
    for attempt in range(1, max(1, max_attempts) + 1):
        try:
            return func()
        except Exception as exc:
            last_exc = exc
            logger.warning("%s 第 %d/%d 次失败: %s", description, attempt, max_attempts, exc)
            if attempt < max_attempts and wait_sec > 0:
                time.sleep(wait_sec)
    if last_exc is not None:
        raise last_exc
    return None


def _upsert_bond_yield_df(conn: sqlite3.Connection, df: pd.DataFrame) -> int:
    if df is None or df.empty:
        return 0
    records = []
    for _, r in df.iterrows():
        cname = str(r.get("曲线名称", "")).strip()
        dt_val = r.get("日期")
        if not cname or dt_val is None or pd.isna(dt_val):
            continue
        dt_iso = pd.to_datetime(dt_val).date().isoformat()
        records.append(
            (
                cname,
                dt_iso,
                _as_float(r.get("3月")),
                _as_float(r.get("6月")),
                _as_float(r.get("1年")),
                _as_float(r.get("3年")),
                _as_float(r.get("5年")),
                _as_float(r.get("7年")),
                _as_float(r.get("10年")),
                _as_float(r.get("30年")),
            )
        )
    if not records:
        return 0
    with db_transaction(conn):
        conn.executemany(
            """
            INSERT INTO bond_yields (curve_name, date, m3, m6, y1, y3, y5, y7, y10, y30)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(curve_name, date) DO UPDATE SET
                m3=excluded.m3, m6=excluded.m6, y1=excluded.y1, y3=excluded.y3,
                y5=excluded.y5, y7=excluded.y7, y10=excluded.y10, y30=excluded.y30
            """,
            records,
        )
    return len(records)


def _upsert_repo_df(conn: sqlite3.Connection, df: pd.DataFrame) -> int:
    if df is None or df.empty:
        return 0
    records = []
    for _, r in df.iterrows():
        dt_val = r.get("date")
        if dt_val is None or pd.isna(dt_val):
            continue
        dt_iso = pd.to_datetime(dt_val).date().isoformat()
        records.append(
            (
                dt_iso,
                _as_float(r.get("FR001")),
                _as_float(r.get("FR007")),
                _as_float(r.get("FR014")),
                _as_float(r.get("FDR001")),
                _as_float(r.get("FDR007")),
                _as_float(r.get("FDR014")),
            )
        )
    if not records:
        return 0
    with db_transaction(conn):
        conn.executemany(
            """
            INSERT INTO repo_rates (date, fr001, fr007, fr014, fdr001, fdr007, fdr014)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(date) DO UPDATE SET
                fr001=excluded.fr001, fr007=excluded.fr007, fr014=excluded.fr014,
                fdr001=excluded.fdr001, fdr007=excluded.fdr007, fdr014=excluded.fdr014
            """,
            records,
        )
    return len(records)


def fetch_and_cache_bond_yields(
    conn: sqlite3.Connection,
    start_str: str = "20180101",
    end_str: Optional[str] = None,
    refresh: bool = False,
    sleep_seconds: float = 0.5,
    *,
    refresh_date: Optional[str] = None,
) -> int:
    """Fetch ChinaBond yield curves in ~360-day chunks and persist to SQLite."""
    today = datetime.now(SHANGHAI_TZ).date()
    start_dt = datetime.strptime(start_str, "%Y%m%d").date()
    end_dt = datetime.strptime(end_str, "%Y%m%d").date() if end_str else today
    chunks = _iter_date_chunks(start_dt, end_dt, max_days=360)

    total_upserted = 0
    last_exc: Optional[Exception] = None
    for idx, (c_start, c_end) in enumerate(chunks):
        s_iso, e_iso = c_start.isoformat(), c_end.isoformat()
        if not refresh and not (refresh_date and s_iso <= refresh_date <= e_iso):
            with db_lock():
                row = conn.execute(
                    """
                    SELECT COUNT(DISTINCT date) AS n_days, MAX(date) AS max_dt
                    FROM bond_yields
                    WHERE curve_name = '中债国债收益率曲线' AND date >= ? AND date <= ?
                    """,
                    (s_iso, e_iso),
                ).fetchone()
            n_days = int(row["n_days"] or 0)
            max_dt = row["max_dt"]
            is_recent = c_end >= (today - timedelta(days=14))
            if not is_recent and n_days >= 180:
                continue
            if is_recent and max_dt and max_dt >= (today - timedelta(days=2)).isoformat():
                continue

        if idx > 0 and sleep_seconds > 0:
            time.sleep(sleep_seconds)

        s_arg, e_arg = c_start.strftime("%Y%m%d"), c_end.strftime("%Y%m%d")
        logger.info("Fetching bond_china_yield %s..%s", s_arg, e_arg)
        try:
            df = _call_with_retries(
                lambda s=s_arg, e=e_arg: ak.bond_china_yield(start_date=s, end_date=e),
                f"bond_china_yield({s_arg}..{e_arg})",
            )
            total_upserted += _upsert_bond_yield_df(conn, df)
        except Exception as exc:
            last_exc = exc
            logger.warning("bond_china_yield failed for %s..%s: %s", s_arg, e_arg, exc)

    if total_upserted == 0 and last_exc is not None:
        raise last_exc
    return total_upserted


def fetch_fdr007(day: date) -> float:
    """Read today's fixing without updating the daily cache or its freshness marker."""
    target = day.strftime("%Y%m%d")
    rates = ak.interest_rate_repo_hist_cm(start_date=target, end_date=target)
    values = rates.loc[pd.to_datetime(rates["date"]).dt.date == day, "FDR007"]
    if values.empty or not math.isfinite(float(values.iloc[-1])):
        raise ValueError(f"缺少 {day} FDR007")
    return float(values.iloc[-1])


def fetch_and_cache_repo_rates(
    conn: sqlite3.Connection,
    start_year: int = 2018,
    end_year: Optional[int] = None,
    refresh: bool = False,
    sleep_seconds: float = 0.3,
    *,
    refresh_date: Optional[str] = None,
) -> int:
    """Fetch ChinaMoney repo fixing rates (FR/FDR) in yearly chunks and persist."""
    today = datetime.now(SHANGHAI_TZ).date()
    end_yr = end_year or today.year
    total_upserted = 0
    last_exc: Optional[Exception] = None

    for idx, yr in enumerate(range(start_year, end_yr + 1)):
        c_start = date(yr, 1, 1)
        c_end = min(today, date(yr, 12, 31))
        if c_start > c_end:
            continue
        s_iso, e_iso = c_start.isoformat(), c_end.isoformat()

        if not refresh and not (refresh_date and s_iso <= refresh_date <= e_iso):
            with db_lock():
                row = conn.execute(
                    "SELECT COUNT(*) AS n_days, MAX(date) AS max_dt FROM repo_rates WHERE date >= ? AND date <= ?",
                    (s_iso, e_iso),
                ).fetchone()
            n_days = int(row["n_days"] or 0)
            max_dt = row["max_dt"]
            is_recent = yr == today.year
            if not is_recent and n_days >= 180:
                continue
            if is_recent and max_dt and max_dt >= (today - timedelta(days=2)).isoformat():
                continue

        if idx > 0 and sleep_seconds > 0:
            time.sleep(sleep_seconds)

        s_arg, e_arg = c_start.strftime("%Y%m%d"), c_end.strftime("%Y%m%d")
        logger.info("Fetching interest_rate_repo_hist_cm %s..%s", s_arg, e_arg)
        try:
            df = _call_with_retries(
                lambda s=s_arg, e=e_arg: ak.interest_rate_repo_hist_cm(start_date=s, end_date=e),
                f"interest_rate_repo_hist_cm({s_arg}..{e_arg})",
            )
            total_upserted += _upsert_repo_df(conn, df)
        except Exception as exc:
            last_exc = exc
            logger.warning("interest_rate_repo_hist_cm failed for %s..%s: %s", s_arg, e_arg, exc)

    if total_upserted == 0 and last_exc is not None:
        raise last_exc
    return total_upserted


def _is_fresh_timestamp(ts_str: Optional[str], ttl_hours: float) -> bool:
    if not ts_str or ttl_hours <= 0:
        return False
    try:
        dt = datetime.fromisoformat(ts_str)
    except ValueError:
        return False
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=SHANGHAI_TZ)
    return (datetime.now(SHANGHAI_TZ) - dt) < timedelta(hours=ttl_hours)


def _macro_cache_coverage(conn: sqlite3.Connection) -> tuple[int, Optional[str], Optional[str]]:
    with db_lock():
        row = conn.execute(
            """
            SELECT COUNT(*) AS n_days,
                   MAX(CASE WHEN t.y1 IS NOT NULL AND t.y3 IS NOT NULL AND t.y5 IS NOT NULL
                            AND t.y10 IS NOT NULL AND m.y3 IS NOT NULL THEN t.date END) AS curve_date,
                   (SELECT MAX(date) FROM repo_rates WHERE fdr007 IS NOT NULL) AS repo_date
            FROM bond_yields AS t
            LEFT JOIN bond_yields AS m ON m.date = t.date AND m.curve_name = ?
            WHERE t.curve_name = ?
            """,
            (CHINABOND_CURVES[1], CHINABOND_CURVES[0]),
        ).fetchone()
    return int(row["n_days"]), row["curve_date"], row["repo_date"]


def ensure_macro_fresh(
    conn: sqlite3.Connection,
    ttl_hours: float = DATA_CACHE_TTL_HOURS,
    backfill_years: int = MACRO_BACKFILL_YEARS,
    force: bool = False,
    required_date: Optional[str] = None,
) -> dict[str, Any]:
    """Ensure ChinaBond yields & repo rates cover multi-year history and stay fresh."""
    last_refresh = get_fetch_meta("macro_refreshed_at", conn=conn)
    n_days, curve_date, repo_date = _macro_cache_coverage(conn)
    fetch_target = required_date or curve_date
    if (
        not force and n_days >= 750 and fetch_target and curve_date and repo_date
        and min(curve_date, repo_date) >= fetch_target
        and _is_fresh_timestamp(last_refresh, ttl_hours)
    ):
        return {
            "refreshed": False, "n_days": n_days, "max_date": curve_date,
            "repo_degraded": False, "repo_max_date": repo_date,
        }

    today = datetime.now(SHANGHAI_TZ).date()
    repo_failure = None
    if n_days < 750 or force:
        start_dt = date(max(2018, today.year - backfill_years), 1, 1)
        curve_rows = fetch_and_cache_bond_yields(
            conn, start_str=start_dt.strftime("%Y%m%d"), refresh=force,
            refresh_date=required_date if required_date and (curve_date or "") < required_date else None,
        )
        try:
            repo_rows = fetch_and_cache_repo_rates(
                conn, start_year=start_dt.year, refresh=force,
                refresh_date=required_date if required_date and (repo_date or "") < required_date else None,
            )
        except Exception as exc:
            repo_failure = exc
            repo_rows = 0
    else:
        tail_start = today - timedelta(days=30)
        s_arg, e_arg = tail_start.strftime("%Y%m%d"), today.strftime("%Y%m%d")
        df_y = _call_with_retries(
            lambda: ak.bond_china_yield(start_date=s_arg, end_date=e_arg),
            f"bond_china_yield({s_arg}..{e_arg})",
        )
        curve_rows = _upsert_bond_yield_df(conn, df_y)
        try:
            df_r = _call_with_retries(
                lambda: ak.interest_rate_repo_hist_cm(start_date=s_arg, end_date=e_arg),
                f"interest_rate_repo_hist_cm({s_arg}..{e_arg})",
            )
            repo_rows = _upsert_repo_df(conn, df_r)
        except Exception as exc:
            repo_failure = exc
            repo_rows = 0

    n_days, curve_date, repo_date = _macro_cache_coverage(conn)
    target_date = required_date or curve_date or today.isoformat()
    repo_degraded = bool(repo_date and (
        date.fromisoformat(target_date) - date.fromisoformat(repo_date)
    ).days <= REPO_CACHE_MAX_AGE_DAYS and (repo_failure is not None or repo_date < target_date))
    if repo_failure is not None:
        if not repo_degraded:
            raise repo_failure
        logger.warning("回购利率刷新失败，暂用 %s 的缓存: %s", repo_date, repo_failure)

    refreshed = bool(curve_rows and repo_rows and curve_date and repo_date
                     and min(curve_date, repo_date) >= target_date)
    if refreshed:
        set_fetch_meta("macro_refreshed_at", datetime.now(SHANGHAI_TZ).isoformat(), conn=conn)
    else:
        set_fetch_meta("macro_refreshed_at", None, conn=conn)
    return {
        "refreshed": refreshed,
        "n_days": n_days,
        "max_date": curve_date,
        "repo_degraded": repo_degraded,
        "repo_max_date": repo_date,
    }


def _strip_html(text: str) -> str:
    clean = re.sub(r"<[^>]+>", " ", text)
    return re.sub(r"\s+", " ", clean).strip()


def _parse_jbgk_meta(html: str) -> tuple[Optional[str], Optional[str]]:
    """Extract (fund_type, benchmark_text) from EastMoney jbgk HTML."""
    fund_type = None
    benchmark_text = None
    m_type = re.search(r"基金类型\s*</th>\s*<td[^>]*>(.*?)</td>", html, flags=re.S)
    if m_type:
        fund_type = _strip_html(m_type.group(1))
    m_bench = re.search(r"业绩比较基准\s*</th>\s*<td[^>]*>(.*?)</td>", html, flags=re.S)
    if m_bench:
        benchmark_text = _strip_html(m_bench.group(1))
    return fund_type, benchmark_text


def _parse_pingzhongdata(js_text: str) -> dict[str, Any]:
    """Parse EastMoney pingzhongdata JS variables."""
    m_name = re.search(r'fS_name\s*=\s*"([^"]+)"', js_text)
    name = m_name.group(1).strip() if m_name else None

    alloc_date = None
    stock_pct = None
    bond_pct = None
    cash_pct = None
    net_assets = None
    m_alloc = re.search(r"Data_assetAllocation\s*=\s*(\{.*?\});", js_text)
    if m_alloc:
        try:
            alloc = json.loads(m_alloc.group(1))
            cats = alloc.get("categories") or []
            if cats:
                alloc_date = str(cats[-1]).strip()
            for series in alloc.get("series") or []:
                sname = str(series.get("name", ""))
                vals = series.get("data") or []
                last_val = _as_float(vals[-1]) if vals else None
                if "股票" in sname:
                    stock_pct = last_val
                elif "债券" in sname:
                    bond_pct = last_val
                elif "现金" in sname:
                    cash_pct = last_val
                elif "净资产" in sname:
                    net_assets = last_val
        except (ValueError, TypeError):
            pass

    m_dw = re.search(r"Data_netWorthTrend\s*=\s*(\[\{.*?\}\]);", js_text)
    dw_list = json.loads(m_dw.group(1)) if m_dw else []

    m_ac = re.search(r"Data_ACWorthTrend\s*=\s*(\[\[.*?\]\]);", js_text)
    ac_list = json.loads(m_ac.group(1)) if m_ac else []

    return {
        "name": name,
        "alloc_date": alloc_date,
        "stock_pct": stock_pct,
        "bond_pct": bond_pct,
        "cash_pct": cash_pct,
        "net_assets": net_assets,
        "dw_list": dw_list,
        "ac_list": ac_list,
    }


def reconstruct_nav_dataframe(
    code: str,
    dw_list: list[dict[str, Any]],
    ac_list: list[list[Any]],
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Align unit/acc NAV and compute dividend-reinvested total-return NAV series."""
    ac_by_date: dict[str, float] = {}
    for item in ac_list:
        if not isinstance(item, (list, tuple)) or len(item) < 2:
            continue
        dt_iso = _ms_to_shanghai_date(item[0])
        val = _as_float(item[1])
        if dt_iso and val is not None:
            ac_by_date[dt_iso] = val

    rows_by_date: dict[str, dict[str, Any]] = {}
    for item in dw_list:
        if not isinstance(item, dict):
            continue
        dt_iso = _ms_to_shanghai_date(item.get("x"))
        if not dt_iso:
            continue
        unit_nav = _as_float(item.get("y"))
        eq_ret_pct = _as_float(item.get("equityReturn"))
        unit_money = str(item.get("unitMoney") or "").strip()
        rows_by_date[dt_iso] = {
            "code": code,
            "date": dt_iso,
            "unit_nav": unit_nav,
            "acc_nav": ac_by_date.get(dt_iso),
            "equity_return_pct": eq_ret_pct,
            "unit_money": unit_money,
        }

    ordered_dates = sorted(rows_by_date.keys())
    if not ordered_dates:
        return pd.DataFrame(), {"rows": 0, "div_count": 0, "max_abs_daily_ret": 0.0}

    records: list[dict[str, Any]] = []
    reinv = 1.0
    comp_eq = 1.0
    div_count = 0
    max_abs_ret = 0.0
    fallback_eq_count = 0

    prev_unit: Optional[float] = None
    prev_acc: Optional[float] = None

    for idx, dt_iso in enumerate(ordered_dates):
        row = rows_by_date[dt_iso]
        unit_nav = row["unit_nav"]
        acc_nav = row["acc_nav"]
        eq_ret_pct = row["equity_return_pct"]
        eq_ret = (eq_ret_pct / 100.0) if eq_ret_pct is not None else None
        if row["unit_money"]:
            div_count += 1

        if idx == 0:
            daily_ret = 0.0
        else:
            ret_exact: Optional[float] = None
            if (
                unit_nav is not None
                and prev_unit is not None
                and prev_unit > 0
                and acc_nav is not None
                and prev_acc is not None
            ):
                div = (acc_nav - prev_acc) - (unit_nav - prev_unit)
                ret_exact = (unit_nav + div) / prev_unit - 1.0

            if ret_exact is not None:
                if eq_ret is not None and abs(ret_exact - eq_ret) > 0.003:
                    daily_ret = eq_ret
                    fallback_eq_count += 1
                else:
                    daily_ret = ret_exact
            elif eq_ret is not None:
                daily_ret = eq_ret
                fallback_eq_count += 1
            else:
                daily_ret = 0.0

            reinv *= 1.0 + daily_ret
            if eq_ret is not None:
                comp_eq *= 1.0 + eq_ret
            max_abs_ret = max(max_abs_ret, abs(daily_ret))

        records.append(
            {
                "code": code,
                "date": dt_iso,
                "unit_nav": unit_nav,
                "acc_nav": acc_nav,
                "equity_return_pct": eq_ret_pct,
                "reinvested_nav": round(reinv, 8),
                "unit_money": row["unit_money"],
            }
        )
        prev_unit = unit_nav
        prev_acc = acc_nav

    df = pd.DataFrame(records)
    stats = {
        "rows": len(df),
        "first_date": ordered_dates[0],
        "last_date": ordered_dates[-1],
        "div_count": div_count,
        "fallback_eq_count": fallback_eq_count,
        "max_abs_daily_ret": max_abs_ret,
        "reinv_final": reinv,
        "comp_eq_final": comp_eq,
        "cum_diff_pct": (reinv / comp_eq - 1.0) * 100.0 if comp_eq > 0 else 0.0,
    }
    return df, stats


def fetch_and_cache_fund(
    conn: sqlite3.Connection,
    code: str,
    session: Optional[requests.Session] = None,
    refresh: bool = False,
    ttl_hours: Optional[float] = None,
    required_date: Optional[str] = None,
) -> dict[str, Any]:
    """Fetch fund metadata and full NAV history, reconstruct total return, and persist atomically."""
    code = str(code).strip()
    if not refresh:
        with db_lock():
            meta_row = conn.execute("SELECT * FROM fund_meta WHERE code = ?", (code,)).fetchone()
            nav_row = conn.execute(
                "SELECT COUNT(*) AS n, MAX(date) AS max_dt, MIN(date) AS min_dt FROM fund_nav WHERE code = ?",
                (code,),
            ).fetchone()
        has_qualification_data = (
            meta_row is not None
            and bool(str(meta_row["fund_type"] or "").strip())
            and _as_float(meta_row["stock_pct"]) is not None
        )
        if has_qualification_data and nav_row is not None and int(nav_row["n"] or 0) > 10:
            needs_date_catchup = bool(required_date and (not nav_row["max_dt"] or nav_row["max_dt"] < required_date))
            if not needs_date_catchup:
                if ttl_hours is not None:
                    if _is_fresh_timestamp(meta_row["updated_at"], ttl_hours):
                        return {
                            "code": code,
                            "name": meta_row["name"],
                            "cached": True,
                            "rows": int(nav_row["n"]),
                            "first_date": nav_row["min_dt"],
                            "last_date": nav_row["max_dt"],
                        }
                else:
                    today = datetime.now(SHANGHAI_TZ).date()
                    if nav_row["max_dt"] and nav_row["max_dt"] >= (today - timedelta(days=2)).isoformat():
                        return {
                            "code": code,
                            "name": meta_row["name"],
                            "cached": True,
                            "rows": int(nav_row["n"]),
                            "first_date": nav_row["min_dt"],
                            "last_date": nav_row["max_dt"],
                        }

    sess = session or requests.Session()
    sess.headers.update({"User-Agent": "Mozilla/5.0", "Referer": "https://fund.eastmoney.com/"})

    req_timeout = min(15.0, float(AKSHARE_CALL_TIMEOUT_SECONDS))

    def _fetch_pz():
        r = sess.get(f"https://fund.eastmoney.com/pingzhongdata/{code}.js", timeout=req_timeout)
        r.raise_for_status()
        return r.text

    pz_text = _call_with_retries(_fetch_pz, f"pingzhongdata({code})")
    pz = _parse_pingzhongdata(pz_text)
    if not pz["dw_list"]:
        raise ValueError(f"未获取到基金 {code} 的净值历史（请确认基金代码是否正确）")

    # Reconstruct completely in memory BEFORE touching SQLite so failures never leave partial rows
    df_nav, stats = reconstruct_nav_dataframe(code, pz["dw_list"], pz["ac_list"])
    if df_nav.empty:
        raise ValueError(f"基金 {code} 净值重建结果为空")

    fund_type, benchmark_text = None, None
    try:
        def _fetch_jbgk() -> str:
            r_jbgk = sess.get(f"https://fundf10.eastmoney.com/jbgk_{code}.html", timeout=req_timeout)
            r_jbgk.raise_for_status()
            return r_jbgk.text

        jbgk_html = _call_with_retries(
            _fetch_jbgk,
            f"eastmoney_jbgk({code})",
            attempts=min(2, FETCH_RETRY_ATTEMPTS),
        )
        fund_type, benchmark_text = _parse_jbgk_meta(jbgk_html)
    except Exception as exc:
        logger.warning("Failed fetching jbgk for %s: %s", code, exc)

    now_iso = datetime.now(SHANGHAI_TZ).isoformat()
    nav_records = [
        (
            r["code"],
            r["date"],
            r["unit_nav"],
            r["acc_nav"],
            r["equity_return_pct"],
            r["reinvested_nav"],
            r["unit_money"],
        )
        for r in df_nav.to_dict("records")
    ]

    with db_transaction(conn):
        conn.execute(
            """
            INSERT INTO fund_meta (
                code, name, fund_type, benchmark_text, alloc_date,
                stock_pct, bond_pct, cash_pct, net_assets, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(code) DO UPDATE SET
                name=COALESCE(excluded.name, fund_meta.name),
                fund_type=COALESCE(excluded.fund_type, fund_meta.fund_type),
                benchmark_text=COALESCE(excluded.benchmark_text, fund_meta.benchmark_text),
                alloc_date=excluded.alloc_date,
                stock_pct=excluded.stock_pct,
                bond_pct=excluded.bond_pct,
                cash_pct=excluded.cash_pct,
                net_assets=excluded.net_assets,
                updated_at=excluded.updated_at
            """,
            (
                code,
                pz["name"],
                fund_type,
                benchmark_text,
                pz["alloc_date"],
                pz["stock_pct"],
                pz["bond_pct"],
                pz["cash_pct"],
                pz["net_assets"],
                now_iso,
            ),
        )
        conn.executemany(
            """
            INSERT INTO fund_nav (
                code, date, unit_nav, acc_nav, equity_return_pct, reinvested_nav, unit_money
            ) VALUES (?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(code, date) DO UPDATE SET
                unit_nav=excluded.unit_nav,
                acc_nav=excluded.acc_nav,
                equity_return_pct=excluded.equity_return_pct,
                reinvested_nav=excluded.reinvested_nav,
                unit_money=excluded.unit_money
            """,
            nav_records,
        )
    return {"code": code, "name": pz["name"], "cached": False, **stats}


def ensure_fund_fresh(
    conn: sqlite3.Connection,
    code: str,
    ttl_hours: float = DATA_CACHE_TTL_HOURS,
    force: bool = False,
    required_date: Optional[str] = None,
) -> dict[str, Any]:
    """Ensure a single fund's metadata & NAV history are cached within TTL."""
    return fetch_and_cache_fund(
        conn, code=code, refresh=force, ttl_hours=ttl_hours, required_date=required_date
    )


async def async_ensure_macro_fresh(
    conn: sqlite3.Connection,
    ttl_hours: float = DATA_CACHE_TTL_HOURS,
    backfill_years: int = MACRO_BACKFILL_YEARS,
    force: bool = False,
    required_date: Optional[str] = None,
) -> dict[str, Any]:
    loop_id = id(asyncio.get_running_loop())
    lock = _MACRO_REFRESH_LOCKS.setdefault(loop_id, asyncio.Lock())
    with db_lock():
        n_days = conn.execute(
            "SELECT COUNT(*) FROM bond_yields WHERE curve_name = ?", (CHINABOND_CURVES[0],)
        ).fetchone()[0]
    timeout_budget = (
        max(300.0, AKSHARE_CALL_TIMEOUT_SECONDS * 12)
        if force or n_days < 750
        else AKSHARE_CALL_TIMEOUT_SECONDS * (FETCH_RETRY_ATTEMPTS + 1) + 10.0
    )
    return await _run_refresh(
        lock, timeout_budget, ensure_macro_fresh, conn, ttl_hours, backfill_years, force, required_date
    )


async def async_ensure_fund_fresh(
    conn: sqlite3.Connection,
    code: str,
    ttl_hours: float = DATA_CACHE_TTL_HOURS,
    force: bool = False,
    required_date: Optional[str] = None,
) -> dict[str, Any]:
    loop_id = id(asyncio.get_running_loop())
    lock = _FUND_REFRESH_LOCKS.setdefault(loop_id, asyncio.Lock())
    timeout_budget = AKSHARE_CALL_TIMEOUT_SECONDS * (FETCH_RETRY_ATTEMPTS + 1) + 10.0
    return await _run_refresh(lock, timeout_budget, ensure_fund_fresh, conn, code, ttl_hours, force, required_date)


async def _run_refresh(lock: asyncio.Lock, timeout: float, refresh: Callable, *args) -> dict[str, Any]:
    await lock.acquire()
    worker = asyncio.create_task(asyncio.to_thread(refresh, *args))
    _ACTIVE_REFRESHES.add(worker)

    def finished(task: asyncio.Task) -> None:
        _ACTIVE_REFRESHES.discard(task)
        lock.release()
        if not task.cancelled():
            task.exception()

    # The caller can time out, but the running thread owns the lock until its last write.
    worker.add_done_callback(finished)
    return await asyncio.wait_for(asyncio.shield(worker), timeout)


async def wait_for_refreshes() -> None:
    if _ACTIVE_REFRESHES:
        await asyncio.gather(*_ACTIVE_REFRESHES, return_exceptions=True)


def ensure_research_dataset(
    db_path: Path = DEFAULT_DB_PATH,
    funds: tuple[str, ...] = ALL_TARGET_FUNDS,
    refresh: bool = False,
) -> sqlite3.Connection:
    """Ensure all macro curves, repo rates, and target fund NAVs are populated in SQLite."""
    conn = init_db(db_path)
    fetch_and_cache_bond_yields(conn, start_str="20180101", refresh=refresh)
    fetch_and_cache_repo_rates(conn, start_year=2018, refresh=refresh)

    sess = requests.Session()
    for idx, code in enumerate(funds):
        if idx > 0:
            time.sleep(0.2)
        fetch_and_cache_fund(conn, code, session=sess, refresh=refresh)

    return conn


def load_yield_wide(conn: sqlite3.Connection) -> pd.DataFrame:
    """Load wide daily macro table with Treasury, AAA MTN, Bank AAA, and Repo rates."""
    with db_lock():
        df_y = pd.read_sql_query("SELECT * FROM bond_yields ORDER BY date", conn)
        df_r = pd.read_sql_query("SELECT * FROM repo_rates ORDER BY date", conn)
    if df_y.empty:
        return pd.DataFrame()
    df_y["date"] = pd.to_datetime(df_y["date"])

    curve_map = {
        "中债国债收益率曲线": "tsy",
        "中债中短期票据收益率曲线(AAA)": "mtn",
        "中债商业银行普通债收益率曲线(AAA)": "bank",
    }
    tenors = ("m3", "m6", "y1", "y3", "y5", "y7", "y10", "y30")
    frames = []
    for cname, prefix in curve_map.items():
        sub = df_y[df_y["curve_name"] == cname][["date", *tenors]].copy()
        sub = sub.rename(columns={t: f"{prefix}_{t}" for t in tenors}).set_index("date")
        frames.append(sub)

    wide = pd.concat(frames, axis=1).sort_index()

    df_r["date"] = pd.to_datetime(df_r["date"])
    repo = df_r.set_index("date").sort_index().astype(float)
    return wide.join(repo, how="left").reset_index()


def load_fund_nav(conn: sqlite3.Connection, code: str) -> pd.DataFrame:
    """Load a fund's sorted NAV dataframe."""
    with db_lock():
        df = pd.read_sql_query(
            "SELECT date, unit_nav, acc_nav, equity_return_pct, reinvested_nav, unit_money "
            "FROM fund_nav WHERE code = ? ORDER BY date",
            conn,
            params=(str(code).strip(),),
        )
    if not df.empty:
        df["date"] = pd.to_datetime(df["date"])
    return df


def load_fund_meta_row(conn: sqlite3.Connection, code: str) -> Optional[dict[str, Any]]:
    with db_lock():
        row = conn.execute("SELECT * FROM fund_meta WHERE code = ?", (str(code).strip(),)).fetchone()
    return dict(row) if row is not None else None


def load_all_fund_meta(conn: sqlite3.Connection) -> pd.DataFrame:
    """Load all fund metadata rows."""
    return pd.read_sql_query("SELECT * FROM fund_meta ORDER BY code", conn)
