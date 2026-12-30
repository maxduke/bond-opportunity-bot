"""Unit tests for SQLite persistence, observation vs baseline isolation, and cascade delete."""

from __future__ import annotations

import sqlite3

from src.database import (
    SCHEMA_SQL,
    add_whitelist,
    create_rule,
    db_close,
    db_init,
    delete_rule,
    get_briefing_mode,
    get_latest_snapshot,
    get_rule,
    get_snapshot_by_id,
    is_whitelisted,
    init_schema,
    list_briefing_subscribers,
    save_snapshot,
    set_briefing_mode,
    set_rule_active,
    set_rule_threshold,
    update_rule_baseline,
    update_rule_observation,
)
from src.scoring import BondSnapshot


def _sample_snapshot(score: float = 64.0, level: str = "MODERATE", risk: bool = False) -> BondSnapshot:
    return BondSnapshot(
        fund_code="015736",
        fund_name="长盛盛裕纯债D",
        bucket="mid_long_credit",
        bucket_label="中长纯债 / 信用",
        bench_tenor="tsy_y5",
        tenor_label="5Y国债",
        nav_date="2026-12-01",
        macro_date="2026-12-01",
        score=score,
        raw_level=level,
        effective_level=level,
        knife_capped=False,
        risk_flag=risk,
        risk_reasons=("低估负Carry追高",) if risk else (),
        equity_warning=None,
        yield_3y_score=18.0,
        yield_1y_score=10.0,
        carry_score=12.0,
        credit_spread_score=10.0,
        yield_ma60_score=8.0,
        stabilization_score=6.0,
        bench_yield=2.10,
        yield_3y_pct=0.65,
        yield_1y_pct=0.70,
        fdr007_ma20=1.65,
        carry_bps=45.0,
        credit_3y_bps=48.0,
        yield_vs_ma60_bps=6.0,
        yield_chg5_bps=1.0,
        yield_chg20_bps=4.0,
        nav_ret5_bps=3.0,
        nav_rsi14=52.0,
        unit_nav=1.08,
        reinv_nav=1.20,
    )


def test_whitelist_briefing_and_rule_baseline_isolation(tmp_path):
    db_path = tmp_path / "bond_test.db"
    conn = db_init(db_path=db_path, admin_user_id=1001)
    try:
        assert is_whitelisted(1001, conn=conn)
        assert not is_whitelisted(2002, conn=conn)
        assert add_whitelist(2002, conn=conn)
        set_briefing_mode(2002, "smart", conn=conn)
        assert get_briefing_mode(2002, conn=conn) == "smart"
        subs = list_briefing_subscribers(conn=conn)
        assert [s["user_id"] for s in subs] == [2002]

        rule = create_rule(
            user_id=2002,
            fund_code="015736",
            fund_name="长盛盛裕纯债D",
            bucket="mid_long_credit",
            is_pure_bond=True,
            min_score=60.0,
            score=50.0,
            level="WATCH",
            risk_flag=False,
            nav_date="2026-11-30",
            conn=conn,
        )
        assert rule["alert_baseline_score"] == 50.0
        assert rule["alert_baseline_level"] == "WATCH"

        # Manual check updates display observation ONLY
        update_rule_observation(
            rule["id"], score=78.0, level="STRONG", risk_flag=True, nav_date="2026-12-01", conn=conn
        )
        updated = get_rule(rule["id"], conn=conn)
        assert updated["last_score"] == 78.0
        assert updated["last_level"] == "STRONG"
        assert updated["last_risk_flag"] == 1
        assert updated["alert_baseline_score"] == 50.0
        assert updated["alert_baseline_level"] == "WATCH"
        assert updated["alert_baseline_risk_flag"] == 0

        # Scheduled baseline advance updates alert baseline
        update_rule_baseline(rule["id"], score=78.0, level="STRONG", risk_flag=True, conn=conn)
        after_base = get_rule(rule["id"], conn=conn)
        assert after_base["alert_baseline_score"] == 78.0
        assert after_base["alert_baseline_level"] == "STRONG"

        # Pause & re-enable refreshes baseline
        set_rule_active(rule["id"], False, conn=conn)
        assert get_rule(rule["id"], conn=conn)["is_active"] == 0
        set_rule_active(
            rule["id"],
            True,
            baseline_score=55.0,
            baseline_level="WATCH",
            baseline_risk_flag=False,
            nav_date="2026-12-02",
            conn=conn,
        )
        re_enabled = get_rule(rule["id"], conn=conn)
        assert re_enabled["is_active"] == 1
        assert re_enabled["alert_baseline_score"] == 55.0

        set_rule_threshold(rule["id"], 65.5, conn=conn)
        assert get_rule(rule["id"], conn=conn)["min_score"] == 65.5

        snap_id = save_snapshot(rule["id"], 2002, _sample_snapshot(), is_alert=True, conn=conn)
        assert get_latest_snapshot(rule["id"], conn=conn)["id"] == snap_id
        assert get_snapshot_by_id(snap_id, conn=conn)["score"] == 64.0

        assert delete_rule(rule["id"], conn=conn) is True
        assert get_snapshot_by_id(snap_id, conn=conn) is None
    finally:
        db_close()


def test_rule_baseline_migrates_existing_database(tmp_path):
    path = tmp_path / "before_qualification.db"
    old_schema = (
        SCHEMA_SQL.replace("    alert_baseline_qual TEXT,\n", "")
        .replace("    last_pushed_date TEXT,\n", "")
        .replace("    alert_baseline_risk_reasons TEXT,\n", "")
    )
    with sqlite3.connect(path) as conn:
        conn.executescript(old_schema)
        conn.execute(
            """
            INSERT INTO bond_rules
                (user_id, fund_code, bucket, is_pure_bond, alert_baseline_score, created_at, updated_at)
            VALUES (1, '015736', 'mid_long_credit', 0, 80, '2026-12-01', '2026-12-01')
            """
        )
    conn.close()

    upgraded = db_init(path, admin_user_id=1)
    try:
        rule = get_rule(1, conn=upgraded)
        assert rule["alert_baseline_score"] == 80.0
        assert rule["alert_baseline_qual"] == "equity_hybrid"
        assert rule["last_pushed_date"] is None
        assert rule["alert_baseline_risk_reasons"] is None
        update_rule_baseline(
            1, 80.0, "STRONG", True, conn=upgraded, qualification="pure_bond",
            pushed_date="2026-12-02", risk_reasons=["低估负Carry追高"],
        )
        init_schema(upgraded)
        rule = get_rule(1, conn=upgraded)
        assert rule["alert_baseline_qual"] == "pure_bond"
        assert rule["last_pushed_date"] == "2026-12-02"
        assert rule["alert_baseline_risk_reasons"] == "低估负Carry追高"
    finally:
        db_close()


def test_threshold_migration_once_and_respects_environment(monkeypatch):
    for default, expected in [(45, 45), (60, 60), (55, 60)]:
        monkeypatch.setattr("src.database.BOND_ALERT_THRESHOLD", default)
        conn = sqlite3.connect(":memory:")
        conn.row_factory = sqlite3.Row
        init_schema(conn)
        ids = [create_rule(1001, code, "债基", "mid_long_credit", True, threshold, conn=conn)["id"]
               for code, threshold in [("001235", 60), ("015736", 62.5)]]
        conn.execute("PRAGMA user_version = 1")
        init_schema(conn)
        assert [get_rule(i, conn=conn)["min_score"] for i in ids] == [expected, 62.5]
        conn.execute("UPDATE bond_rules SET min_score = 60")
        init_schema(conn)
        assert get_rule(ids[0], conn=conn)["min_score"] == 60
        conn.close()
