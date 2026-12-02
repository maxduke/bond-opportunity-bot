"""Offline tests for Telegram handlers, inline callbacks, and daily briefing job."""

from __future__ import annotations

import asyncio
from datetime import datetime
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from src import handlers, jobs
from src.database import (
    add_whitelist,
    create_rule,
    db_close,
    db_init,
    get_rule,
    list_user_rules,
    set_briefing_mode,
)
from src.scoring import BondSnapshot, MacroOverview


def _make_snap(code: str, name: str, score: float, level: str, risk: bool = False) -> BondSnapshot:
    return BondSnapshot(
        fund_code=code,
        fund_name=name,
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


def _make_overview() -> MacroOverview:
    return MacroOverview(
        date="2026-12-01",
        tsy_y1=1.17,
        tsy_y1_pct3y=0.11,
        tsy_y3=1.24,
        tsy_y3_pct3y=0.05,
        tsy_y5=1.31,
        tsy_y5_pct3y=0.02,
        tsy_y10=1.56,
        tsy_y10_pct3y=0.01,
        tsy_y30=2.05,
        fdr007=1.38,
        fdr007_ma20=1.37,
        credit_3y_bps=48.0,
        credit_3y_pct3y=0.76,
        credit_5y_bps=46.0,
        credit_5y_pct3y=0.75,
    )


class _FakeMessage:
    def __init__(self, text: str = ""):
        self.text = text
        self.replies: list[tuple[str, dict]] = []

    async def reply_text(self, text: str, **kwargs):
        msg = _FakeMessage(text)
        self.replies.append((text, kwargs))
        return msg

    async def edit_text(self, text: str, **kwargs):
        self.text = text
        self.replies.append((text, kwargs))
        return self


@pytest.fixture
def temp_db(tmp_path):
    conn = db_init(tmp_path / "handlers_test.db", admin_user_id=1001)
    yield conn
    db_close()


def test_unauthorized_user_blocked(temp_db):
    msg = _FakeMessage("/bondlist")
    upd = SimpleNamespace(effective_user=SimpleNamespace(id=9999), message=msg, callback_query=None)
    ctx = SimpleNamespace(args=[])
    asyncio.run(handlers.list_rules_command(upd, ctx))
    assert any("白名单" in txt for txt, _ in msg.replies)


def test_addbond_check_and_detail_callback(temp_db, monkeypatch):
    async def fake_eval(fund_code, bucket=None, prev_snapshot=None, force_refresh=False):
        return (
            _make_snap(fund_code, "长盛盛裕纯债D", 68.5, "MODERATE"),
            {"is_pure_bond": True, "meta": {}},
            _make_overview(),
        )

    monkeypatch.setattr(handlers, "evaluate_fund_for_rule", fake_eval)

    # 1. /addbond 015736
    msg = _FakeMessage("/addbond 015736")
    upd = SimpleNamespace(effective_user=SimpleNamespace(id=1001), message=msg, callback_query=None)
    ctx = SimpleNamespace(args=["015736"])
    asyncio.run(handlers.add_bond_command(upd, ctx))

    rules = list_user_rules(1001, conn=temp_db)
    assert len(rules) == 1
    rid = rules[0]["id"]
    assert rules[0]["alert_baseline_score"] == 68.5

    # Extract snapshot_id from inline button
    last_text, last_kw = msg.replies[-1][0], msg.replies[-1][1]
    # Note: edit_text was called on status_msg returned by reply_text
    status_msg = msg  # verify rule + snapshot persisted
    # 2. /bondcheck <id> with higher score -> updates last_score, NOT alert_baseline_score
    async def fake_eval_high(fund_code, bucket=None, prev_snapshot=None, force_refresh=False):
        return (
            _make_snap(fund_code, "长盛盛裕纯债D", 78.0, "STRONG"),
            {"is_pure_bond": True, "meta": {}},
            _make_overview(),
        )

    monkeypatch.setattr(handlers, "evaluate_fund_for_rule", fake_eval_high)
    msg_chk = _FakeMessage(f"/bondcheck {rid}")
    upd_chk = SimpleNamespace(effective_user=SimpleNamespace(id=1001), message=msg_chk, callback_query=None)
    asyncio.run(handlers.check_bond_command(upd_chk, SimpleNamespace(args=[str(rid)])))

    r_after = get_rule(rid, conn=temp_db)
    assert r_after["last_score"] == 78.0
    assert r_after["alert_baseline_score"] == 68.5

    # 3. Detail callback reads persisted snapshot without calling evaluate_fund_for_rule
    cb_msg = _FakeMessage()
    query = SimpleNamespace(
        data="bond:detail:2",
        answer=AsyncMock(),
        message=cb_msg,
        edit_message_text=AsyncMock(),
        edit_message_reply_markup=AsyncMock(),
    )
    upd_cb = SimpleNamespace(effective_user=SimpleNamespace(id=1001), message=None, callback_query=query)
    asyncio.run(handlers.bond_callback(upd_cb, SimpleNamespace()))
    assert any("完整评分明细" in t and "78.0/100" in t for t, _ in cb_msg.replies)


def test_addpresets_imports_nine_funds_idempotently(temp_db, monkeypatch):
    async def fake_macro(conn, ttl_hours=6.0, backfill_years=4, force=False):
        return {"refreshed": False, "n_days": 1000, "max_date": "2026-12-01"}

    async def fake_eval(fund_code, bucket=None, prev_snapshot=None, force_refresh=False):
        return (
            _make_snap(fund_code, f"基金{fund_code}", 52.0, "WATCH"),
            {"is_pure_bond": True, "meta": {}},
            _make_overview(),
        )

    monkeypatch.setattr(handlers, "async_ensure_macro_fresh", fake_macro)
    monkeypatch.setattr(handlers, "evaluate_fund_for_rule", fake_eval)

    msg = _FakeMessage("/addpresets")
    upd = SimpleNamespace(effective_user=SimpleNamespace(id=1001), message=msg, callback_query=None)
    asyncio.run(handlers.add_presets_command(upd, SimpleNamespace(args=[])))
    assert len(list_user_rules(1001, conn=temp_db)) == 9

    # Running a second time skips all 9
    msg2 = _FakeMessage("/addpresets")
    upd2 = SimpleNamespace(effective_user=SimpleNamespace(id=1001), message=msg2, callback_query=None)
    asyncio.run(handlers.add_presets_command(upd2, SimpleNamespace(args=[])))
    assert len(list_user_rules(1001, conn=temp_db)) == 9


def test_daily_briefing_job_smart_trigger_dedup_and_failure_preserves_baseline(temp_db, monkeypatch):
    add_whitelist(2002, conn=temp_db)
    set_briefing_mode(1001, "smart", conn=temp_db)
    set_briefing_mode(2002, "smart", conn=temp_db)

    r1 = create_rule(
        1001, "015736", "长盛盛裕纯债D", "mid_long_credit", True, 60.0,
        score=50.0, level="WATCH", risk_flag=False, nav_date="2026-11-30", conn=temp_db
    )
    r2 = create_rule(
        2002, "015736", "长盛盛裕纯债D", "mid_long_credit", True, 75.0,
        score=50.0, level="WATCH", risk_flag=False, nav_date="2026-11-30", conn=temp_db
    )

    fund_calls: list[str] = []

    async def fake_macro(conn, ttl_hours=6.0, backfill_years=4, force=False):
        return {"refreshed": False}

    async def fake_fund(conn, code, ttl_hours=6.0, force=False):
        fund_calls.append(code)
        return {"cached": True}

    monkeypatch.setattr(jobs, "is_trading_day", lambda d: True)
    monkeypatch.setattr(jobs, "async_ensure_macro_fresh", fake_macro)
    monkeypatch.setattr(jobs, "async_ensure_fund_fresh", fake_fund)
    monkeypatch.setattr(jobs, "load_yield_wide", lambda conn: object())
    monkeypatch.setattr(jobs, "prepare_macro_features", lambda w: object())
    monkeypatch.setattr(jobs, "extract_macro_overview", lambda m: _make_overview())
    monkeypatch.setattr(jobs, "load_fund_meta_row", lambda conn, code: {"name": "长盛盛裕纯债D", "stock_pct": 0.0})
    monkeypatch.setattr(jobs, "load_fund_nav", lambda conn, code: SimpleNamespace(empty=False))
    # 65.0 MODERATE crosses 1001's 60.0 threshold, does NOT cross 2002's 75.0 threshold
    monkeypatch.setattr(
        jobs,
        "evaluate_latest_snapshot",
        lambda **kwargs: _make_snap("015736", "长盛盛裕纯债D", 65.0, "MODERATE", risk=False),
    )

    sent: list[tuple[int, str]] = []

    async def fake_send(chat_id, text, **kwargs):
        sent.append((chat_id, text))

    ctx = SimpleNamespace(bot=SimpleNamespace(send_message=fake_send), bot_data={})
    asyncio.run(jobs.daily_briefing_job(ctx))

    # Deduplicated: 015736 fetched once even though 2 subscribers hold it
    assert fund_calls == ["015736"]
    # Only 1001 triggered smart notification; 2002 remained silent and synchronized baseline
    assert [uid for uid, _ in sent] == [1001]
    assert get_rule(r1["id"], conn=temp_db)["alert_baseline_score"] == 65.0
    assert get_rule(r2["id"], conn=temp_db)["alert_baseline_score"] == 65.0

    # Now test send failure preserves old baseline on trigger
    monkeypatch.setattr(
        jobs,
        "evaluate_latest_snapshot",
        lambda **kwargs: _make_snap("015736", "长盛盛裕纯债D", 80.0, "STRONG", risk=False),
    )

    async def failing_send(chat_id, text, **kwargs):
        raise RuntimeError("telegram timeout")

    ctx_fail = SimpleNamespace(bot=SimpleNamespace(send_message=failing_send), bot_data={})
    asyncio.run(jobs.daily_briefing_job(ctx_fail))
    assert get_rule(r1["id"], conn=temp_db)["alert_baseline_score"] == 65.0
    assert get_rule(r2["id"], conn=temp_db)["alert_baseline_score"] == 65.0
