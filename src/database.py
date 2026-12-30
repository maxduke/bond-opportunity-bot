"""Thread-safe SQLite persistence for Bond Opportunity Bot."""

from __future__ import annotations

import json
import logging
import os
import sqlite3
import threading
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import Any, Optional
from zoneinfo import ZoneInfo

from .config import ADMIN_USER_ID, BOND_ALERT_THRESHOLD, DB_FILE

logger = logging.getLogger(__name__)
SHANGHAI_TZ = ZoneInfo("Asia/Shanghai")

_DB_LOCK = threading.RLock()
_CONN: Optional[sqlite3.Connection] = None
_CONN_PATH: Optional[str] = None

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS bond_yields (
    curve_name TEXT NOT NULL,
    date TEXT NOT NULL,
    m3 REAL,
    m6 REAL,
    y1 REAL,
    y3 REAL,
    y5 REAL,
    y7 REAL,
    y10 REAL,
    y30 REAL,
    PRIMARY KEY (curve_name, date)
);

CREATE TABLE IF NOT EXISTS repo_rates (
    date TEXT PRIMARY KEY,
    fr001 REAL,
    fr007 REAL,
    fr014 REAL,
    fdr001 REAL,
    fdr007 REAL,
    fdr014 REAL
);

CREATE TABLE IF NOT EXISTS fund_meta (
    code TEXT PRIMARY KEY,
    name TEXT,
    fund_type TEXT,
    benchmark_text TEXT,
    alloc_date TEXT,
    stock_pct REAL,
    bond_pct REAL,
    cash_pct REAL,
    net_assets REAL,
    updated_at TEXT
);

CREATE TABLE IF NOT EXISTS fund_nav (
    code TEXT NOT NULL,
    date TEXT NOT NULL,
    unit_nav REAL,
    acc_nav REAL,
    equity_return_pct REAL,
    reinvested_nav REAL,
    unit_money TEXT,
    PRIMARY KEY (code, date)
);

CREATE TABLE IF NOT EXISTS whitelist (
    user_id INTEGER PRIMARY KEY,
    briefing_mode TEXT NOT NULL DEFAULT 'off',
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS bond_rules (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id INTEGER NOT NULL,
    fund_code TEXT NOT NULL,
    fund_name TEXT,
    bucket TEXT NOT NULL,
    is_pure_bond INTEGER NOT NULL DEFAULT 1,
    min_score REAL NOT NULL DEFAULT 45.0,
    is_active INTEGER NOT NULL DEFAULT 1,
    last_score REAL,
    last_level TEXT,
    last_risk_flag INTEGER,
    last_nav_date TEXT,
    alert_baseline_score REAL,
    alert_baseline_level TEXT,
    alert_baseline_risk_flag INTEGER,
    alert_baseline_risk_reasons TEXT,
    alert_baseline_qual TEXT,
    last_pushed_date TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    UNIQUE(user_id, fund_code)
);

CREATE TABLE IF NOT EXISTS bond_snapshots (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    rule_id INTEGER NOT NULL REFERENCES bond_rules(id) ON DELETE CASCADE,
    user_id INTEGER NOT NULL,
    fund_code TEXT NOT NULL,
    nav_date TEXT NOT NULL,
    macro_date TEXT NOT NULL,
    score REAL NOT NULL,
    raw_level TEXT NOT NULL,
    effective_level TEXT NOT NULL,
    knife_capped INTEGER NOT NULL DEFAULT 0,
    risk_flag INTEGER NOT NULL DEFAULT 0,
    risk_reasons TEXT,
    equity_warning TEXT,
    breakdown_json TEXT NOT NULL,
    is_alert INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS fetch_meta (
    key TEXT PRIMARY KEY,
    value TEXT
);

CREATE INDEX IF NOT EXISTS idx_bond_yields_date ON bond_yields(date);
CREATE INDEX IF NOT EXISTS idx_fund_nav_code_date ON fund_nav(code, date);
CREATE INDEX IF NOT EXISTS idx_bond_rules_user ON bond_rules(user_id, is_active);
CREATE INDEX IF NOT EXISTS idx_bond_snapshots_rule ON bond_snapshots(rule_id, id DESC);
"""


def _now_iso() -> str:
    return datetime.now(SHANGHAI_TZ).isoformat()


def _ensure_writable_db_dir(db_path: Path) -> None:
    parent = db_path.parent
    parent.mkdir(parents=True, exist_ok=True)
    if not os.access(parent, os.W_OK | os.X_OK):
        raise PermissionError(
            f"数据库目录不可写: {parent}。若使用 Docker 挂载卷，请确保目录所有者为 10001:10001。"
        )
    if db_path.exists() and not os.access(db_path, os.W_OK):
        raise PermissionError(f"数据库文件不可写: {db_path}")


def init_schema(conn: sqlite3.Connection) -> None:
    """Create all tables, indexes, and incremental migrations on an open SQLite connection."""
    conn.execute("PRAGMA foreign_keys = ON")
    conn.executescript(SCHEMA_SQL)
    with db_transaction(conn):
        # Reclassify the former default once, preserving future explicit bucket choices.
        if conn.execute("PRAGMA user_version").fetchone()[0] == 0:
            conn.execute(
                "UPDATE bond_rules SET bucket = 'mid_long_rate' "
                "WHERE fund_code = '001021' AND bucket = 'mid_long_credit'"
            )
            conn.execute("PRAGMA user_version = 1")

        if conn.execute("PRAGMA user_version").fetchone()[0] < 2:
            # Legacy rules have no marker distinguishing the default from an explicit 60.
            if BOND_ALERT_THRESHOLD == 45.0:
                conn.execute("UPDATE bond_rules SET min_score = 45 WHERE min_score = 60")
            conn.execute("PRAGMA user_version = 2")

        existing_cols = {row[1] for row in conn.execute("PRAGMA table_info(bond_rules)")}
        if "alert_baseline_qual" not in existing_cols:
            conn.execute("ALTER TABLE bond_rules ADD COLUMN alert_baseline_qual TEXT")
            conn.execute(
                "UPDATE bond_rules SET alert_baseline_qual = "
                "CASE WHEN is_pure_bond = 1 THEN 'pure_bond' ELSE 'equity_hybrid' END "
                "WHERE alert_baseline_score IS NOT NULL"
            )
        if "last_pushed_date" not in existing_cols:
            conn.execute("ALTER TABLE bond_rules ADD COLUMN last_pushed_date TEXT")
        if "alert_baseline_risk_reasons" not in existing_cols:
            conn.execute("ALTER TABLE bond_rules ADD COLUMN alert_baseline_risk_reasons TEXT")


def db_init(db_path: str | Path | None = None, admin_user_id: int | None = None) -> sqlite3.Connection:
    """Initialize global SQLite connection, schema, and admin whitelist entry."""
    global _CONN, _CONN_PATH
    resolved = str(Path(db_path or DB_FILE).expanduser())
    with _DB_LOCK:
        if _CONN is not None and _CONN_PATH == resolved:
            return _CONN
        if _CONN is not None:
            _CONN.close()
            _CONN = None
        path_obj = Path(resolved)
        _ensure_writable_db_dir(path_obj)
        conn = sqlite3.connect(resolved, check_same_thread=False)
        conn.execute("PRAGMA journal_mode = WAL")
        conn.execute("PRAGMA busy_timeout = 5000")
        conn.row_factory = sqlite3.Row
        init_schema(conn)
        _CONN = conn
        _CONN_PATH = resolved

        target_admin = ADMIN_USER_ID if admin_user_id is None else admin_user_id
        if target_admin is not None:
            add_whitelist(target_admin, conn=conn)
        logger.info("SQLite 数据库初始化完成: %s", resolved)
        return conn


def get_db() -> sqlite3.Connection:
    """Return active global SQLite connection, initializing if needed."""
    with _DB_LOCK:
        if _CONN is None:
            return db_init()
        return _CONN


def db_close() -> None:
    """Close global SQLite connection cleanly."""
    global _CONN, _CONN_PATH
    with _DB_LOCK:
        if _CONN is not None:
            _CONN.close()
            _CONN = None
            _CONN_PATH = None


def _row_to_dict(row: Optional[sqlite3.Row]) -> Optional[dict[str, Any]]:
    return dict(row) if row is not None else None


@contextmanager
def db_lock():
    """Acquire the global SQLite lock for thread-safe connection access."""
    with _DB_LOCK:
        yield


@contextmanager
def db_transaction(conn: Optional[sqlite3.Connection] = None):
    """Execute SQLite writes inside a locked, atomic transaction with rollback on error."""
    c = conn or get_db()
    with _DB_LOCK:
        if c.in_transaction:
            c.rollback()
        c.execute("BEGIN IMMEDIATE")
        try:
            yield c
            c.commit()
        except Exception:
            if c.in_transaction:
                c.rollback()
            raise


# --- fetch_meta helpers ---


def get_fetch_meta(key: str, conn: Optional[sqlite3.Connection] = None) -> Optional[str]:
    c = conn or get_db()
    with _DB_LOCK:
        row = c.execute("SELECT value FROM fetch_meta WHERE key = ?", (key,)).fetchone()
        return str(row["value"]) if row is not None and row["value"] is not None else None


def set_fetch_meta(key: str, value: Optional[str], conn: Optional[sqlite3.Connection] = None) -> None:
    c = conn or get_db()
    with _DB_LOCK:
        if value is None:
            c.execute("DELETE FROM fetch_meta WHERE key = ?", (key,))
        else:
            c.execute(
                "INSERT INTO fetch_meta (key, value) VALUES (?, ?) "
                "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
                (key, str(value)),
            )
        c.commit()


# --- Whitelist & briefing subscription ---


def is_whitelisted(user_id: int, conn: Optional[sqlite3.Connection] = None) -> bool:
    c = conn or get_db()
    with _DB_LOCK:
        row = c.execute("SELECT 1 FROM whitelist WHERE user_id = ?", (int(user_id),)).fetchone()
        return row is not None


def add_whitelist(user_id: int, conn: Optional[sqlite3.Connection] = None) -> bool:
    c = conn or get_db()
    with _DB_LOCK:
        cur = c.execute(
            "INSERT OR IGNORE INTO whitelist (user_id, briefing_mode, created_at) VALUES (?, 'off', ?)",
            (int(user_id), _now_iso()),
        )
        c.commit()
        return cur.rowcount > 0


def remove_whitelist(user_id: int, conn: Optional[sqlite3.Connection] = None) -> bool:
    c = conn or get_db()
    with _DB_LOCK:
        cur = c.execute("DELETE FROM whitelist WHERE user_id = ?", (int(user_id),))
        c.commit()
        return cur.rowcount > 0


def list_whitelist(conn: Optional[sqlite3.Connection] = None) -> list[dict[str, Any]]:
    c = conn or get_db()
    with _DB_LOCK:
        rows = c.execute(
            "SELECT user_id, briefing_mode, created_at FROM whitelist ORDER BY user_id"
        ).fetchall()
        return [dict(r) for r in rows]


def get_briefing_mode(user_id: int, conn: Optional[sqlite3.Connection] = None) -> str:
    c = conn or get_db()
    with _DB_LOCK:
        row = c.execute("SELECT briefing_mode FROM whitelist WHERE user_id = ?", (int(user_id),)).fetchone()
        return str(row["briefing_mode"]) if row is not None else "off"


def set_briefing_mode(user_id: int, mode: str, conn: Optional[sqlite3.Connection] = None) -> bool:
    mode_norm = str(mode).strip().lower()
    if mode_norm not in ("on", "smart", "off"):
        raise ValueError(f"无效简报模式: {mode}")
    c = conn or get_db()
    with _DB_LOCK:
        cur = c.execute(
            "UPDATE whitelist SET briefing_mode = ? WHERE user_id = ?",
            (mode_norm, int(user_id)),
        )
        c.commit()
        return cur.rowcount > 0


def list_briefing_subscribers(conn: Optional[sqlite3.Connection] = None) -> list[dict[str, Any]]:
    c = conn or get_db()
    with _DB_LOCK:
        rows = c.execute(
            "SELECT user_id, briefing_mode FROM whitelist WHERE briefing_mode IN ('on', 'smart') ORDER BY user_id"
        ).fetchall()
        return [dict(r) for r in rows]


# --- Bond monitoring rules ---


def _normalize_risk_reasons(reasons: Optional[Any]) -> Optional[str]:
    if reasons is None:
        return None
    if isinstance(reasons, str):
        parts = sorted({x.strip() for x in reasons.split(",") if x.strip()})
        return ",".join(parts)
    parts = sorted({str(x).strip() for x in reasons if str(x).strip()})
    return ",".join(parts)


def create_rule(
    user_id: int,
    fund_code: str,
    fund_name: str,
    bucket: str,
    is_pure_bond: bool,
    min_score: float,
    score: Optional[float] = None,
    level: Optional[str] = None,
    risk_flag: Optional[bool] = None,
    nav_date: Optional[str] = None,
    conn: Optional[sqlite3.Connection] = None,
    *,
    qualification: Optional[str] = None,
    initialize_baseline: bool = True,
    risk_reasons: Optional[Any] = None,
) -> dict[str, Any]:
    """Create a bond monitoring rule and initialize both observation and alert baseline."""
    c = conn or get_db()
    now = _now_iso()
    rf_int = int(bool(risk_flag)) if risk_flag is not None else None
    qual = qualification or ("pure_bond" if is_pure_bond else "equity_hybrid")
    if not initialize_baseline:
        base_risk_reasons_val = None
    elif risk_reasons is not None:
        base_risk_reasons_val = _normalize_risk_reasons(risk_reasons)
    elif risk_flag is not None and not risk_flag:
        base_risk_reasons_val = ""
    else:
        base_risk_reasons_val = None
    with _DB_LOCK:
        cur = c.execute(
            """
            INSERT INTO bond_rules (
                user_id, fund_code, fund_name, bucket, is_pure_bond, min_score, is_active,
                last_score, last_level, last_risk_flag, last_nav_date,
                alert_baseline_score, alert_baseline_level, alert_baseline_risk_flag,
                alert_baseline_risk_reasons, alert_baseline_qual,
                created_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, 1, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                int(user_id),
                str(fund_code).strip(),
                str(fund_name).strip(),
                str(bucket).strip(),
                1 if is_pure_bond else 0,
                float(min_score),
                score,
                level,
                rf_int,
                nav_date,
                score if initialize_baseline else None,
                level if initialize_baseline else None,
                rf_int if initialize_baseline else None,
                base_risk_reasons_val,
                qual if initialize_baseline else None,
                now,
                now,
            ),
        )
        c.commit()
        rule_id = int(cur.lastrowid)
        row = c.execute("SELECT * FROM bond_rules WHERE id = ?", (rule_id,)).fetchone()
        return dict(row)


def get_rule(rule_id: int, conn: Optional[sqlite3.Connection] = None) -> Optional[dict[str, Any]]:
    c = conn or get_db()
    with _DB_LOCK:
        row = c.execute("SELECT * FROM bond_rules WHERE id = ?", (int(rule_id),)).fetchone()
        return _row_to_dict(row)


def get_rule_by_code(
    user_id: int,
    fund_code: str,
    conn: Optional[sqlite3.Connection] = None,
) -> Optional[dict[str, Any]]:
    c = conn or get_db()
    with _DB_LOCK:
        row = c.execute(
            "SELECT * FROM bond_rules WHERE user_id = ? AND fund_code = ?",
            (int(user_id), str(fund_code).strip()),
        ).fetchone()
        return _row_to_dict(row)


def list_user_rules(
    user_id: int,
    active_only: bool = False,
    conn: Optional[sqlite3.Connection] = None,
) -> list[dict[str, Any]]:
    c = conn or get_db()
    with _DB_LOCK:
        sql = "SELECT * FROM bond_rules WHERE user_id = ?"
        if active_only:
            sql += " AND is_active = 1"
        sql += " ORDER BY id ASC"
        rows = c.execute(sql, (int(user_id),)).fetchall()
        return [dict(r) for r in rows]


def set_rule_active(
    rule_id: int,
    is_active: bool,
    baseline_score: Optional[float] = None,
    baseline_level: Optional[str] = None,
    baseline_risk_flag: Optional[bool] = None,
    nav_date: Optional[str] = None,
    conn: Optional[sqlite3.Connection] = None,
    *,
    baseline_qual: Optional[str] = None,
    baseline_risk_reasons: Optional[Any] = None,
) -> Optional[dict[str, Any]]:
    c = conn or get_db()
    now = _now_iso()
    with _DB_LOCK:
        if is_active and baseline_score is not None:
            rf_int = int(bool(baseline_risk_flag)) if baseline_risk_flag is not None else 0
            reasons_str = (
                _normalize_risk_reasons(baseline_risk_reasons)
                if baseline_risk_reasons is not None
                else ("" if not rf_int else None)
            )
            c.execute(
                """
                UPDATE bond_rules SET
                    is_active = 1,
                    last_score = ?, last_level = ?, last_risk_flag = ?, last_nav_date = ?,
                    alert_baseline_score = ?, alert_baseline_level = ?, alert_baseline_risk_flag = ?,
                    alert_baseline_risk_reasons = COALESCE(?, alert_baseline_risk_reasons),
                    alert_baseline_qual = COALESCE(?, alert_baseline_qual),
                    updated_at = ?
                WHERE id = ?
                """,
                (
                    baseline_score,
                    baseline_level,
                    rf_int,
                    nav_date,
                    baseline_score,
                    baseline_level,
                    rf_int,
                    reasons_str,
                    baseline_qual,
                    now,
                    int(rule_id),
                ),
            )
        else:
            c.execute(
                "UPDATE bond_rules SET is_active = ?, updated_at = ? WHERE id = ?",
                (1 if is_active else 0, now, int(rule_id)),
            )
        c.commit()
        return get_rule(rule_id, conn=c)


def set_rule_threshold(
    rule_id: int,
    min_score: float,
    conn: Optional[sqlite3.Connection] = None,
) -> Optional[dict[str, Any]]:
    c = conn or get_db()
    with _DB_LOCK:
        c.execute(
            "UPDATE bond_rules SET min_score = ?, updated_at = ? WHERE id = ?",
            (float(min_score), _now_iso(), int(rule_id)),
        )
        c.commit()
        return get_rule(rule_id, conn=c)


def delete_rule(rule_id: int, conn: Optional[sqlite3.Connection] = None) -> bool:
    c = conn or get_db()
    with _DB_LOCK:
        cur = c.execute("DELETE FROM bond_rules WHERE id = ?", (int(rule_id),))
        c.commit()
        return cur.rowcount > 0


def update_rule_observation(
    rule_id: int,
    score: float,
    level: str,
    risk_flag: bool,
    nav_date: str,
    fund_name: Optional[str] = None,
    is_pure_bond: Optional[bool] = None,
    conn: Optional[sqlite3.Connection] = None,
) -> None:
    """Update display observation ONLY without advancing alert baseline."""
    c = conn or get_db()
    pure_val = None if is_pure_bond is None else (1 if is_pure_bond else 0)
    with _DB_LOCK:
        c.execute(
            """
            UPDATE bond_rules SET
                fund_name = COALESCE(?, fund_name),
                is_pure_bond = COALESCE(?, is_pure_bond),
                last_score = ?,
                last_level = ?,
                last_risk_flag = ?,
                last_nav_date = ?,
                updated_at = ?
            WHERE id = ?
            """,
            (
                fund_name,
                pure_val,
                float(score),
                str(level),
                1 if risk_flag else 0,
                str(nav_date),
                _now_iso(),
                int(rule_id),
            ),
        )
        c.commit()


def update_rule_baseline(
    rule_id: int,
    score: float,
    level: str,
    risk_flag: bool,
    conn: Optional[sqlite3.Connection] = None,
    *,
    qualification: Optional[str] = None,
    pushed_date: Optional[str] = None,
    risk_reasons: Optional[Any] = None,
) -> None:
    """Advance scheduled briefing/alert baseline (including qualification, risk reasons & pushed date)."""
    c = conn or get_db()
    reasons_str = (
        _normalize_risk_reasons(risk_reasons)
        if risk_reasons is not None
        else ("" if not risk_flag else None)
    )
    with _DB_LOCK:
        c.execute(
            """
            UPDATE bond_rules SET
                alert_baseline_score = ?,
                alert_baseline_level = ?,
                alert_baseline_risk_flag = ?,
                alert_baseline_risk_reasons = COALESCE(?, alert_baseline_risk_reasons),
                alert_baseline_qual = COALESCE(?, alert_baseline_qual),
                last_pushed_date = COALESCE(?, last_pushed_date),
                updated_at = ?
            WHERE id = ?
            """,
            (
                float(score),
                str(level),
                1 if risk_flag else 0,
                reasons_str,
                qualification,
                pushed_date,
                _now_iso(),
                int(rule_id),
            ),
        )
        c.commit()


# --- Snapshots ---


def save_snapshot(
    rule_id: int,
    user_id: int,
    snapshot: Any,
    is_alert: bool = False,
    conn: Optional[sqlite3.Connection] = None,
) -> int:
    """Persist a BondSnapshot row and return its snapshot ID."""
    c = conn or get_db()
    breakdown = snapshot.to_breakdown_dict()
    risk_reasons_str = ",".join(snapshot.risk_reasons)
    with _DB_LOCK:
        cur = c.execute(
            """
            INSERT INTO bond_snapshots (
                rule_id, user_id, fund_code, nav_date, macro_date,
                score, raw_level, effective_level, knife_capped, risk_flag,
                risk_reasons, equity_warning, breakdown_json, is_alert, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                int(rule_id),
                int(user_id),
                snapshot.fund_code,
                snapshot.nav_date,
                snapshot.macro_date,
                float(snapshot.score),
                snapshot.raw_level,
                snapshot.effective_level,
                1 if snapshot.knife_capped else 0,
                1 if snapshot.risk_flag else 0,
                risk_reasons_str,
                snapshot.equity_warning,
                json.dumps(breakdown, ensure_ascii=False),
                1 if is_alert else 0,
                _now_iso(),
            ),
        )
        c.commit()
        return int(cur.lastrowid)


def get_latest_snapshot(
    rule_id: int,
    conn: Optional[sqlite3.Connection] = None,
) -> Optional[dict[str, Any]]:
    c = conn or get_db()
    with _DB_LOCK:
        row = c.execute(
            "SELECT * FROM bond_snapshots WHERE rule_id = ? ORDER BY id DESC LIMIT 1",
            (int(rule_id),),
        ).fetchone()
        return _row_to_dict(row)


def get_snapshot_by_id(
    snapshot_id: int,
    conn: Optional[sqlite3.Connection] = None,
) -> Optional[dict[str, Any]]:
    c = conn or get_db()
    with _DB_LOCK:
        row = c.execute("SELECT * FROM bond_snapshots WHERE id = ?", (int(snapshot_id),)).fetchone()
        return _row_to_dict(row)
