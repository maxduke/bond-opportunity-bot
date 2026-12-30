"""Offline tests for Telegram handlers, inline callbacks, and daily briefing job."""

from __future__ import annotations

import asyncio
from datetime import date, datetime, timezone
from html.parser import HTMLParser
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from src import config, handlers, jobs, market
from src.database import (
    add_whitelist,
    create_rule,
    db_close,
    db_init,
    get_latest_snapshot,
    get_rule,
    list_user_rules,
    save_snapshot,
    set_briefing_mode,
    set_rule_active,
)
from src.formatters import format_check_summary, format_daily_briefing_chunks
from src.scoring import QUAL_EQUITY_HYBRID, QUAL_PURE_BOND, QUAL_UNVERIFIED, BondSnapshot, MacroOverview


def _make_snap(
    code: str,
    name: str,
    score: float,
    level: str,
    risk: bool = False,
    *,
    bucket: str = "mid_long_credit",
    bucket_label: str = "中长纯债 / 信用",
    bench_tenor: str = "tsy_y5",
    tenor_label: str = "5Y国债",
    raw_level: str | None = None,
    knife_capped: bool = False,
    qualification: str = QUAL_PURE_BOND,
    equity_warning: str | None = None,
    is_stale: bool = False,
    stale_reasons: tuple[str, ...] = (),
    nav_date: str = "2026-12-01",
    macro_date: str = "2026-12-01",
    carry_bps: float = 45.0,
    yield_vs_ma60_bps: float = 6.0,
    yield_3y_pct: float = 0.65,
    yield_1y_pct: float = 0.70,
    credit_3y_bps: float = 48.0,
    nav_rsi14: float = 52.0,
    score_delta: float | None = None,
    risk_reasons: tuple[str, ...] | None = None,
) -> BondSnapshot:
    resolved_reasons = (
        risk_reasons if risk_reasons is not None else (("低估负Carry追高",) if risk else ())
    )
    return BondSnapshot(
        fund_code=code,
        fund_name=name,
        bucket=bucket,
        bucket_label=bucket_label,
        bench_tenor=bench_tenor,
        tenor_label=tenor_label,
        nav_date=nav_date,
        macro_date=macro_date,
        score=score,
        raw_level=raw_level or level,
        effective_level=level,
        knife_capped=knife_capped,
        risk_flag=risk,
        risk_reasons=resolved_reasons,
        equity_warning=equity_warning,
        yield_3y_score=18.0,
        yield_1y_score=10.0,
        carry_score=12.0,
        credit_spread_score=10.0,
        yield_ma60_score=8.0,
        stabilization_score=6.0,
        bench_yield=2.10,
        yield_3y_pct=yield_3y_pct,
        yield_1y_pct=yield_1y_pct,
        fdr007_ma20=1.65,
        carry_bps=carry_bps,
        credit_3y_bps=credit_3y_bps,
        yield_vs_ma60_bps=yield_vs_ma60_bps,
        yield_chg5_bps=1.0,
        yield_chg20_bps=4.0,
        nav_ret5_bps=3.0,
        nav_rsi14=nav_rsi14,
        unit_nav=1.08,
        reinv_nav=1.20,
        score_delta=score_delta,
        qualification=qualification,
        is_stale=is_stale,
        stale_reasons=stale_reasons,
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
        self.children: list[_FakeMessage] = []

    async def reply_text(self, text: str, **kwargs):
        msg = _FakeMessage(text)
        self.replies.append((text, kwargs))
        self.children.append(msg)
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
    async def fake_eval(fund_code, bucket=None, prev_snapshot=None, force_refresh=False, **kwargs):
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

    # 2. /bondcheck <id> with higher score -> updates last_score, NOT alert_baseline_score
    async def fake_eval_high(fund_code, bucket=None, prev_snapshot=None, force_refresh=False, **kwargs):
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
    async def fake_macro(conn, ttl_hours=6.0, backfill_years=4, force=False, **kwargs):
        return {"refreshed": False, "n_days": 1000, "max_date": "2026-12-01"}

    async def fake_eval(fund_code, bucket=None, prev_snapshot=None, force_refresh=False, **kwargs):
        return (
            _make_snap(fund_code, f"基金{fund_code}", 52.0, "WATCH"),
            {"is_pure_bond": True, "meta": {}},
            _make_overview(),
        )

    monkeypatch.setattr(handlers, "async_ensure_macro_fresh", fake_macro)
    monkeypatch.setattr(handlers, "evaluate_fund_for_rule", fake_eval)
    monkeypatch.setattr(handlers, "expected_scoring_date", AsyncMock(return_value="2026-12-01"))

    msg = _FakeMessage("/addpresets")
    upd = SimpleNamespace(effective_user=SimpleNamespace(id=1001), message=msg, callback_query=None)
    asyncio.run(handlers.add_presets_command(upd, SimpleNamespace(args=[])))
    assert len(list_user_rules(1001, conn=temp_db)) == 9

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

    async def fake_macro(conn, ttl_hours=6.0, backfill_years=4, force=False, **kwargs):
        return {"refreshed": False}

    async def fake_fund(conn, code, ttl_hours=6.0, force=False, **kwargs):
        fund_calls.append(code)
        return {"cached": True}

    async def fake_trading(d):
        return True

    monkeypatch.setattr(jobs, "async_is_trading_day", fake_trading)
    monkeypatch.setattr(jobs, "async_ensure_macro_fresh", fake_macro)
    monkeypatch.setattr(jobs, "async_ensure_fund_fresh", fake_fund)
    monkeypatch.setattr(jobs, "load_yield_wide", lambda conn: object())
    monkeypatch.setattr(jobs, "prepare_macro_features", lambda w: object())
    monkeypatch.setattr(jobs, "extract_macro_overview", lambda m: _make_overview())
    monkeypatch.setattr(jobs, "load_fund_meta_row", lambda conn, code: {"name": "长盛盛裕纯债D", "stock_pct": 0.0})
    monkeypatch.setattr(jobs, "load_fund_nav", lambda conn, code: SimpleNamespace(empty=False))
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

    assert fund_calls == ["015736"]
    assert [uid for uid, _ in sent] == [1001]
    assert get_rule(r1["id"], conn=temp_db)["alert_baseline_score"] == 65.0
    assert get_rule(r2["id"], conn=temp_db)["alert_baseline_score"] == 65.0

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


def test_stale_snapshot_and_knife_cap_and_dynamic_equity_disqualification(temp_db, monkeypatch):
    set_briefing_mode(1001, "on", conn=temp_db)
    # Rule starts falsely labeled is_pure_bond=1
    r_stale = create_rule(
        1001, "015736", "长盛盛裕纯债D", "mid_long_credit", True, 60.0,
        score=50.0, level="WATCH", risk_flag=False, nav_date="2026-11-30", conn=temp_db
    )
    r_knife = create_rule(
        1001, "007562", "景顺长城景泰纯利债券A", "mid_long_credit", True, 75.0,
        score=50.0, level="WATCH", risk_flag=False, nav_date="2026-11-30", conn=temp_db
    )
    r_hybrid = create_rule(
        1001, "110008", "易方达稳健收益债券B", "mid_long_credit", True, 60.0,
        score=50.0, level="WATCH", risk_flag=False, nav_date="2026-11-30", conn=temp_db
    )

    async def fake_trading(d):
        return True

    async def fake_macro(conn, **kwargs):
        return {"refreshed": True}

    async def fake_fund(conn, code, **kwargs):
        return {"cached": False}

    def fake_eval(fund_code, **kwargs):
        if fund_code == "015736":
            return _make_snap(
                "015736", "长盛盛裕纯债D", 88.0, "RARE",
                is_stale=True, stale_reasons=("基金净值仍停留在 2026-12-01",),
            )
        if fund_code == "007562":
            return _make_snap(
                "007562", "景顺长城景泰纯利债券A", 100.0, "MODERATE",
                raw_level="RARE", knife_capped=True,
            )
        return _make_snap(
            "110008", "易方达稳健收益债券B", 82.0, "STRONG",
            qualification=QUAL_EQUITY_HYBRID,
            equity_warning="含权提示：最新披露股票仓位 18.0%，属固收+/二级债基，不参与纯债入场提醒",
        )

    monkeypatch.setattr(jobs, "async_is_trading_day", fake_trading)
    monkeypatch.setattr(jobs, "async_ensure_macro_fresh", fake_macro)
    monkeypatch.setattr(jobs, "async_ensure_fund_fresh", fake_fund)
    monkeypatch.setattr(jobs, "load_yield_wide", lambda conn: object())
    monkeypatch.setattr(jobs, "prepare_macro_features", lambda w: object())
    monkeypatch.setattr(jobs, "extract_macro_overview", lambda m: _make_overview())
    monkeypatch.setattr(jobs, "load_fund_meta_row", lambda conn, code: {"name": code, "stock_pct": 18.0 if code == "110008" else 0.0})
    monkeypatch.setattr(jobs, "load_fund_nav", lambda conn, code: SimpleNamespace(empty=False))
    monkeypatch.setattr(jobs, "evaluate_latest_snapshot", fake_eval)

    sent: list[str] = []

    async def fake_send(chat_id, text, **kwargs):
        sent.append(text)

    ctx = SimpleNamespace(bot=SimpleNamespace(send_message=fake_send), bot_data={})
    asyncio.run(jobs.daily_briefing_job(ctx))

    assert len(sent) == 1
    msg_txt = sent[0]
    assert "🟢适合配置" not in msg_txt
    assert "今日数据待更新" in msg_txt
    assert "纯债资格提示" in msg_txt
    # Stale rule baseline must NOT advance
    assert get_rule(r_stale["id"], conn=temp_db)["alert_baseline_score"] == 50.0
    # Knife-capped rule smart trigger must be None
    assert jobs.evaluate_smart_trigger(r_knife, fake_eval("007562")) is None
    # Dynamic qualification updated DB rule to is_pure_bond=0
    assert get_rule(r_hybrid["id"], conn=temp_db)["is_pure_bond"] == 0


def test_mid_job_unsubscription_and_rule_pause_aborts_send(temp_db, monkeypatch):
    set_briefing_mode(1001, "on", conn=temp_db)
    r1 = create_rule(
        1001, "015736", "长盛盛裕纯债D", "mid_long_credit", True, 60.0,
        score=50.0, level="WATCH", risk_flag=False, nav_date="2026-11-30", conn=temp_db
    )

    async def fake_trading(d):
        return True

    async def fake_macro(conn, **kwargs):
        return {"refreshed": True}

    async def fake_fund(conn, code, **kwargs):
        # User disables briefing mid-flight while fund is refreshing
        set_briefing_mode(1001, "off", conn=temp_db)
        set_rule_active(r1["id"], False, conn=temp_db)
        return {"cached": False}

    monkeypatch.setattr(jobs, "async_is_trading_day", fake_trading)
    monkeypatch.setattr(jobs, "async_ensure_macro_fresh", fake_macro)
    monkeypatch.setattr(jobs, "async_ensure_fund_fresh", fake_fund)
    monkeypatch.setattr(jobs, "load_yield_wide", lambda conn: object())
    monkeypatch.setattr(jobs, "prepare_macro_features", lambda w: object())
    monkeypatch.setattr(jobs, "extract_macro_overview", lambda m: _make_overview())
    monkeypatch.setattr(jobs, "load_fund_meta_row", lambda conn, code: {"name": code, "stock_pct": 0.0})
    monkeypatch.setattr(jobs, "load_fund_nav", lambda conn, code: SimpleNamespace(empty=False))
    monkeypatch.setattr(
        jobs, "evaluate_latest_snapshot",
        lambda **kwargs: _make_snap("015736", "长盛盛裕纯债D", 75.0, "STRONG"),
    )

    sent: list[str] = []

    async def fake_send(chat_id, text, **kwargs):
        sent.append(text)

    ctx = SimpleNamespace(bot=SimpleNamespace(send_message=fake_send), bot_data={})
    asyncio.run(jobs.daily_briefing_job(ctx))

    assert sent == []
    assert get_rule(r1["id"], conn=temp_db)["alert_baseline_score"] == 50.0


@pytest.mark.parametrize("interrupt", ["send_failure", "unsubscribe"])
def test_90_rules_split_under_telegram_limit_and_partial_failure_keeps_baseline(temp_db, monkeypatch, interrupt):
    set_briefing_mode(1001, "on", conn=temp_db)
    items = []
    rules_created = []
    for i in range(1, 91):
        code = f"{i:06d}"
        r = create_rule(
            1001, code, f"测试长期纯债基金{i:02d}", "mid_long_credit", True, 60.0,
            score=50.0, level="WATCH", risk_flag=False, nav_date="2026-11-30", conn=temp_db
        )
        rules_created.append(r)
        items.append((r, _make_snap(code, f"测试长期纯债基金{i:02d}", 65.0, "MODERATE"), None))

    chunks = format_daily_briefing_chunks(_make_overview(), items, [])
    assert len(chunks) >= 2
    assert all("🟢适合配置" in c and "<code>000" in c for c in chunks)
    assert all(len(c) <= 3800 for c in chunks)

    # Simulate partial send failure on chunk #2 inside daily_briefing_job
    async def fake_trading(d):
        return True

    async def fake_macro(conn, **kwargs):
        return {"refreshed": False}

    async def fake_fund(conn, code, **kwargs):
        return {"cached": True}

    monkeypatch.setattr(jobs, "async_is_trading_day", fake_trading)
    monkeypatch.setattr(jobs, "async_ensure_macro_fresh", fake_macro)
    monkeypatch.setattr(jobs, "async_ensure_fund_fresh", fake_fund)
    monkeypatch.setattr(jobs, "load_yield_wide", lambda conn: object())
    monkeypatch.setattr(jobs, "prepare_macro_features", lambda w: object())
    monkeypatch.setattr(jobs, "extract_macro_overview", lambda m: _make_overview())
    monkeypatch.setattr(jobs, "load_fund_meta_row", lambda conn, code: {"name": f"测试长期纯债基金{int(code):02d}", "stock_pct": 0.0})
    monkeypatch.setattr(jobs, "load_fund_nav", lambda conn, code: SimpleNamespace(empty=False))
    monkeypatch.setattr(
        jobs, "evaluate_latest_snapshot",
        lambda fund_code, fund_name, **kwargs: _make_snap(fund_code, fund_name, 65.0, "MODERATE"),
    )

    calls = 0

    async def partial_fail_send(chat_id, text, **kwargs):
        nonlocal calls
        calls += 1
        if interrupt == "unsubscribe":
            set_briefing_mode(1001, "off", conn=temp_db)
        elif calls == 2:
            raise RuntimeError("chunk 2 failed")

    ctx = SimpleNamespace(bot=SimpleNamespace(send_message=partial_fail_send), bot_data={})
    asyncio.run(jobs.daily_briefing_job(ctx))
    assert calls == (1 if interrupt == "unsubscribe" else 2)
    assert get_rule(rules_created[0]["id"], conn=temp_db)["alert_baseline_score"] == 50.0


def test_calendar_coverage_warning_and_dotenv_loader(tmp_path, monkeypatch):
    monkeypatch.setattr(market, "LOCAL_CALENDAR_COVERAGE_END", date(2026, 10, 7))
    monkeypatch.setattr(market, "_load_remote_trade_days", lambda: {date(2026, 12, 31)})
    warn = asyncio.run(market.async_check_calendar_coverage(warn_days=30, today_date=date(2026, 12, 15)))
    assert warn is not None and "2026-12-31" in warn

    env_file = tmp_path / ".env"
    env_file.write_text('FOO_TEST_KEY="from_file"\nALREADY_SET_KEY=ignored\n# comment\n', encoding="utf-8")
    monkeypatch.delenv("FOO_TEST_KEY", raising=False)
    monkeypatch.setenv("ALREADY_SET_KEY", "from_env")
    config._load_dotenv(env_file)
    assert config.os.environ["FOO_TEST_KEY"] == "from_file"
    assert config.os.environ["ALREADY_SET_KEY"] == "from_env"


@pytest.mark.parametrize("initial_state", ["stale", "timeout"])
@pytest.mark.parametrize("already_pushed", [False, True])
def test_stale_rule_schedules_bounded_once_catchup_and_sends_only_late_rules(
    temp_db, monkeypatch, initial_state, already_pushed,
):
    set_briefing_mode(1001, "on", conn=temp_db)
    r_fresh = create_rule(
        1001, "007194", "长城短债A", "short_credit", True, 60.0,
        score=50.0, level="WATCH", risk_flag=False, nav_date="2026-11-30", conn=temp_db
    )
    r_late = create_rule(
        1001, "015736", "长盛盛裕纯债D", "mid_long_credit", True, 60.0,
        score=50.0, level="WATCH", risk_flag=False, nav_date="2026-11-30", conn=temp_db
    )

    late_is_stale = True
    fund_fetches: list[str] = []

    async def fake_trading(d):
        return True

    async def fake_macro(conn, **kwargs):
        return {"refreshed": True}

    async def fake_fund(conn, code, **kwargs):
        fund_fetches.append(code)
        if code == "015736" and late_is_stale and initial_state == "timeout":
            raise TimeoutError("NAV request timed out")
        return {"cached": False}

    def fake_eval(fund_code, fund_name, **kwargs):
        if fund_code == "007194":
            return _make_snap("007194", "长城短债A", 55.0, "WATCH", is_stale=False)
        return _make_snap(
            "015736",
            "长盛盛裕纯债D",
            72.0,
            "MODERATE",
            is_stale=late_is_stale,
            stale_reasons=("基金净值仍停留在 2026-12-01",) if late_is_stale else (),
        )

    monkeypatch.setattr(jobs, "async_is_trading_day", fake_trading)
    monkeypatch.setattr(jobs, "async_ensure_macro_fresh", fake_macro)
    monkeypatch.setattr(jobs, "async_ensure_fund_fresh", fake_fund)
    monkeypatch.setattr(jobs, "load_yield_wide", lambda conn: object())
    monkeypatch.setattr(jobs, "prepare_macro_features", lambda w: object())
    monkeypatch.setattr(jobs, "extract_macro_overview", lambda m: _make_overview())
    monkeypatch.setattr(jobs, "load_fund_meta_row", lambda conn, code: {"name": code, "stock_pct": 0.0})
    monkeypatch.setattr(jobs, "load_fund_nav", lambda conn, code: SimpleNamespace(empty=False))
    monkeypatch.setattr(jobs, "evaluate_latest_snapshot", fake_eval)

    scheduled_once: list[dict] = []

    class FakeJobQueue:
        def run_once(self, callback, when, name=None, data=None):
            scheduled_once.append({"callback": callback, "when": when, "name": name, "data": data})

    sent: list[str] = []

    async def fake_send(chat_id, text, **kwargs):
        sent.append(text)

    bot_data: dict = {}
    jq = FakeJobQueue()
    ctx = SimpleNamespace(bot=SimpleNamespace(send_message=fake_send), bot_data=bot_data, job_queue=jq, job=None)

    # 1. Initial 21:30 run: r_fresh advances baseline, r_late stays at 50.0, 1 retry scheduled
    asyncio.run(jobs.daily_briefing_job(ctx))
    assert len(sent) == 1
    assert get_rule(r_fresh["id"], conn=temp_db)["alert_baseline_score"] == 55.0
    assert get_rule(r_late["id"], conn=temp_db)["alert_baseline_score"] == 50.0
    assert len(scheduled_once) == 1
    assert scheduled_once[0]["data"]["target_rules_by_user"] == {1001: {r_late["id"]}}

    # 2. Running initial job again on same day must NOT schedule a second retry
    if already_pushed:
        late_is_stale = False
    asyncio.run(jobs.daily_briefing_job(ctx))
    assert len(scheduled_once) == 1

    # 3. Late NAV arrives before catch-up fires: ONLY 015736 is fetched & sent, no duplicate 007194
    late_is_stale = False
    fund_fetches.clear()
    sent.clear()
    ctx_catchup = SimpleNamespace(
        bot=SimpleNamespace(send_message=fake_send),
        bot_data=bot_data,
        job_queue=jq,
        job=SimpleNamespace(data=scheduled_once[0]["data"]),
    )
    asyncio.run(jobs.daily_briefing_job(ctx_catchup))

    if already_pushed:
        assert fund_fetches == []
        assert sent == []
        assert get_rule(r_late["id"], conn=temp_db)["alert_baseline_score"] == 72.0
        return

    assert fund_fetches == ["015736"]
    assert len(sent) == 1
    assert "晚间延迟数据补发简报" in sent[0]
    assert "015736" in sent[0]
    assert "007194" not in sent[0]
    assert get_rule(r_late["id"], conn=temp_db)["alert_baseline_score"] == 72.0


def test_smart_trigger_uses_previous_qualification(temp_db):
    rule = create_rule(
        1001, "015736", "基金", "mid_long_credit", False, 75.0,
        score=80.0, level="STRONG", risk_flag=False, qualification=QUAL_UNVERIFIED, conn=temp_db,
    )
    snap = _make_snap("015736", "基金", 80.0, "STRONG")
    assert jobs.evaluate_smart_trigger(rule, snap) == "跨阈值达标"


def test_scoring_date_and_summary_eligibility(monkeypatch):
    async def trading(target):
        return target.weekday() < 5

    monkeypatch.setattr(market, "async_is_trading_day", trading)
    before_release = datetime(2026, 11, 30, 9, 29, tzinfo=timezone.utc)
    at_release = datetime(2026, 11, 30, 9, 30, tzinfo=timezone.utc)
    assert asyncio.run(market.expected_scoring_date(before_release)) == "2026-11-27"
    assert asyncio.run(market.expected_scoring_date(at_release)) == "2026-11-30"

    for stale, qualification in ((True, QUAL_PURE_BOND), (False, QUAL_UNVERIFIED)):
        snap = _make_snap("015736", "基金", 80.0, "STRONG", is_stale=stale, qualification=qualification)
        text, _ = format_check_summary(1, snap)
        assert "配置建议" not in text
    valid = _make_snap("015736", "基金", 80.0, "STRONG")
    assert "配置建议" in format_check_summary(1, valid)[0]


def test_risk_warning_hysteresis_prevents_flapping_and_silent_clear(temp_db, monkeypatch):
    set_briefing_mode(1001, "smart", conn=temp_db)
    r = create_rule(
        1001, "007097", "汇添富中债1-3年国开债A", "rate_1_3y", True, 60.0,
        score=20.0, level="NEUTRAL", risk_flag=False, nav_date="2026-12-08", conn=temp_db,
    )

    cur_snap_ref: list[BondSnapshot] = []

    async def fake_trading(d):
        return True

    async def fake_macro(conn, **kwargs):
        return {"refreshed": False}

    async def fake_fund(conn, code, **kwargs):
        return {"cached": True}

    monkeypatch.setattr(jobs, "async_is_trading_day", fake_trading)
    monkeypatch.setattr(jobs, "async_ensure_macro_fresh", fake_macro)
    monkeypatch.setattr(jobs, "async_ensure_fund_fresh", fake_fund)
    monkeypatch.setattr(jobs, "load_yield_wide", lambda conn: object())
    monkeypatch.setattr(jobs, "prepare_macro_features", lambda w: object())
    monkeypatch.setattr(jobs, "extract_macro_overview", lambda m: _make_overview())
    monkeypatch.setattr(jobs, "load_fund_meta_row", lambda conn, code: {"name": "汇添富中债1-3年国开债A", "stock_pct": 0.0})
    monkeypatch.setattr(jobs, "load_fund_nav", lambda conn, code: SimpleNamespace(empty=False))
    monkeypatch.setattr(jobs, "evaluate_latest_snapshot", lambda **kwargs: cur_snap_ref[0])

    sent: list[str] = []

    async def fake_send(chat_id, text, **kwargs):
        sent.append(text)

    ctx = SimpleNamespace(bot=SimpleNamespace(send_message=fake_send), bot_data={})

    # 1. Entry into neg-carry risk (-9.1 bps) -> pushes once
    cur_snap_ref.append(_make_snap(
        "007097", "汇添富中债1-3年国开债A", 19.1, "NEUTRAL", risk=True,
        bucket="rate_1_3y", bucket_label="1-3年政金/利率", bench_tenor="tsy_y3", tenor_label="3Y国债",
        carry_bps=-20.0, yield_vs_ma60_bps=-9.1, yield_3y_pct=0.05,
    ))
    asyncio.run(jobs.daily_briefing_job(ctx))
    assert len(sent) == 1
    assert get_rule(r["id"], conn=temp_db)["alert_baseline_risk_flag"] == 1

    # 2. Bounces slightly to -7.5 bps (inside hysteresis buffer <= -5.0 bps) -> silent & retains the reason only
    sent.clear()
    cur_snap_ref[0] = _make_snap(
        "007097", "汇添富中债1-3年国开债A", 20.5, "NEUTRAL", risk=False,
        bucket="rate_1_3y", bucket_label="1-3年政金/利率", bench_tenor="tsy_y3", tenor_label="3Y国债",
        carry_bps=-15.0, yield_vs_ma60_bps=-7.5, yield_3y_pct=0.08,
    )
    asyncio.run(jobs.daily_briefing_job(ctx))
    assert sent == []
    baseline = get_rule(r["id"], conn=temp_db)
    assert baseline["alert_baseline_risk_flag"] == 0
    assert baseline["alert_baseline_risk_reasons"] == "低估负Carry追高"

    # 3. Dips back to -8.5 bps next day -> NO flapping alert!
    cur_snap_ref[0] = _make_snap(
        "007097", "汇添富中债1-3年国开债A", 19.5, "NEUTRAL", risk=True,
        bucket="rate_1_3y", bucket_label="1-3年政金/利率", bench_tenor="tsy_y3", tenor_label="3Y国债",
        carry_bps=-18.0, yield_vs_ma60_bps=-8.5, yield_3y_pct=0.06,
    )
    asyncio.run(jobs.daily_briefing_job(ctx))
    assert sent == []

    # 4. Exits buffer cleanly (-2.0 bps, yield_3y_pct=0.25) -> silent clear & resets baseline flag
    cur_snap_ref[0] = _make_snap(
        "007097", "汇添富中债1-3年国开债A", 30.0, "NEUTRAL", risk=False,
        bucket="rate_1_3y", bucket_label="1-3年政金/利率", bench_tenor="tsy_y3", tenor_label="3Y国债",
        carry_bps=10.0, yield_vs_ma60_bps=-2.0, yield_3y_pct=0.25,
    )
    asyncio.run(jobs.daily_briefing_job(ctx))
    assert sent == []
    assert get_rule(r["id"], conn=temp_db)["alert_baseline_risk_flag"] == 0

    # 5. New independent risk cycle -> pushes again
    cur_snap_ref[0] = _make_snap(
        "007097", "汇添富中债1-3年国开债A", 18.0, "NEUTRAL", risk=True,
        bucket="rate_1_3y", bucket_label="1-3年政金/利率", bench_tenor="tsy_y3", tenor_label="3Y国债",
        carry_bps=-22.0, yield_vs_ma60_bps=-10.0, yield_3y_pct=0.04,
    )
    asyncio.run(jobs.daily_briefing_job(ctx))
    assert len(sent) == 1


def test_batch_check_reuses_macro_once(temp_db, monkeypatch):
    create_rule(1001, "004155", "中信保诚至泰中短债A", "short_credit", True, 60.0, conn=temp_db)
    create_rule(1001, "015736", "长盛盛裕纯债D", "mid_long_credit", True, 60.0, conn=temp_db)
    create_rule(1001, "007097", "汇添富中债1-3年国开债A", "rate_1_3y", True, 60.0, conn=temp_db)

    macro_calls = 0

    async def fake_macro(conn, **kwargs):
        nonlocal macro_calls
        macro_calls += 1
        return {"refreshed": False}

    async def fake_fund(conn, code, **kwargs):
        return {"cached": True}

    monkeypatch.setattr(handlers, "expected_scoring_date", AsyncMock(return_value="2026-12-01"))
    monkeypatch.setattr(handlers, "async_ensure_macro_fresh", fake_macro)
    monkeypatch.setattr(handlers, "async_ensure_fund_fresh", fake_fund)
    monkeypatch.setattr(handlers, "load_yield_wide", lambda conn: SimpleNamespace(empty=True))
    monkeypatch.setattr(handlers, "load_fund_meta_row", lambda conn, code: {"name": code, "stock_pct": 0.0})
    monkeypatch.setattr(handlers, "load_fund_nav", lambda conn, code: SimpleNamespace(empty=False))
    monkeypatch.setattr(
        handlers,
        "evaluate_latest_snapshot",
        lambda fund_code, fund_name, **kwargs: _make_snap(fund_code, fund_name, 55.0, "WATCH"),
    )

    msg = _FakeMessage("/bondcheck")
    upd = SimpleNamespace(effective_user=SimpleNamespace(id=1001), message=msg, callback_query=None)
    asyncio.run(handlers.check_bond_command(upd, SimpleNamespace(args=[])))
    assert macro_calls == 1


def test_toggle_resume_handles_fetch_error_and_html_escapes_errors(temp_db, monkeypatch):
    r = create_rule(1001, "015736", "基金<A&B>", "mid_long_credit", True, 60.0, conn=temp_db)
    set_rule_active(r["id"], False, conn=temp_db)

    async def failing_eval(*args, **kwargs):
        raise TimeoutError("upstream timeout <502>")

    monkeypatch.setattr(handlers, "evaluate_fund_for_rule", failing_eval)
    cb_msg = _FakeMessage()
    query = SimpleNamespace(
        data=f"bond:toggle:{r['id']}:0",
        answer=AsyncMock(),
        message=cb_msg,
        edit_message_text=AsyncMock(),
    )
    upd = SimpleNamespace(effective_user=SimpleNamespace(id=1001), message=None, callback_query=query)
    asyncio.run(handlers.bond_callback(upd, SimpleNamespace()))
    assert any("恢复规则" in txt and "upstream timeout" in txt for txt, _ in cb_msg.replies)

    # /addpresets HTML escapes error strings containing <Response [502]>
    monkeypatch.setattr(handlers, "expected_scoring_date", AsyncMock(return_value="2026-12-01"))
    monkeypatch.setattr(handlers, "async_ensure_macro_fresh", AsyncMock(return_value={"refreshed": False}))
    monkeypatch.setattr(handlers, "load_yield_wide", lambda conn: SimpleNamespace(empty=True))

    async def fail_preset(code, **kwargs):
        raise RuntimeError("<Response [502]>")

    monkeypatch.setattr(handlers, "evaluate_fund_for_rule", fail_preset)
    msg_pre = _FakeMessage("/addpresets")
    upd_pre = SimpleNamespace(effective_user=SimpleNamespace(id=1001), message=msg_pre, callback_query=None)
    asyncio.run(handlers.add_presets_command(upd_pre, SimpleNamespace(args=[])))
    final_html = msg_pre.children[-1].text
    assert "&lt;Response [502]&gt;" in final_html


def test_briefing_groups_identical_stale_reasons_and_uses_plain_chinese():
    items = [
        (
            {"id": 5, "min_score": 60.0},
            _make_snap(
                "015736", "长盛盛裕纯债D", 21.7, "NEUTRAL",
                bucket="mid_long_credit", bucket_label="中长纯债 / 信用",
                is_stale=True, nav_date="2026-12-08", score_delta=0.0,
                stale_reasons=("基金净值仍停留在 2026-12-08（待更新至 2026-12-09）",),
            ),
            None,
        ),
        (
            {"id": 2, "min_score": 60.0},
            _make_snap(
                "007194", "长城短债A", 20.4, "NEUTRAL",
                bucket="short_credit", bucket_label="短债 / 中短信用",
                is_stale=True, nav_date="2026-12-08", score_delta=0.0,
                stale_reasons=("基金净值仍停留在 2026-12-08（待更新至 2026-12-09）",),
            ),
            None,
        ),
        (
            {"id": 7, "min_score": 60.0},
            _make_snap(
                "007097", "汇添富中债1-3年国开债A", 19.1, "NEUTRAL", risk=True,
                bucket="rate_1_3y", bucket_label="1-3年政金/利率", bench_tenor="tsy_y3", tenor_label="3Y国债",
                nav_date="2026-12-09", carry_bps=-20.0, yield_vs_ma60_bps=-9.1, score_delta=-0.2,
            ),
            "进入风险预警",
        ),
    ]
    chunks = format_daily_briefing_chunks(_make_overview(), items, [])
    text = "\n".join(chunks)
    assert "今日结论" in text
    assert "[1-3Y利率]" in text
    assert "利率偏低且倒挂（追高易回撤）" in text
    assert "基金净值仍停留在 2026-12-08（待更新至 2026-12-09）：#5 长盛盛裕纯债D (<code>015736</code>)、#2 长城短债A (<code>007194</code>)" in text
    assert "(+0.0)" not in text


class _BalancedHTMLValidator(HTMLParser):
    def __init__(self):
        super().__init__()
        self.stack: list[str] = []

    def handle_starttag(self, tag, attrs):
        self.stack.append(tag)

    def handle_endtag(self, tag):
        assert self.stack and self.stack[-1] == tag, f"Mismatched tag </{tag}> vs {self.stack}"
        self.stack.pop()


def test_120_grouped_stale_rules_split_cleanly_with_valid_html():
    items = []
    for i in range(1, 121):
        code = f"{i:06d}"
        items.append(
            (
                {"id": i, "min_score": 60.0},
                _make_snap(
                    code, f"长盛盛裕纯债测试{i:03d}号", 21.0, "NEUTRAL",
                    is_stale=True, nav_date="2026-12-08",
                    stale_reasons=("基金净值仍停留在 2026-12-08（待更新至 2026-12-09）",),
                ),
                None,
            )
        )
    chunks = format_daily_briefing_chunks(_make_overview(), items, [])
    assert len(chunks) >= 3
    assert all(len(c) <= 3800 for c in chunks)
    for chunk in chunks:
        parser = _BalancedHTMLValidator()
        parser.feed(chunk)
        parser.close()
        assert parser.stack == []
    joined = "\n".join(chunks)
    for i in range(1, 121):
        assert f"<code>{i:06d}</code>" in joined


def test_stale_or_unverified_card_hides_buy_action_labels():
    forbidden = ("重点加配", "可分批买", "高位分批", "配置建议")
    for stale, qual in ((True, QUAL_PURE_BOND), (False, QUAL_UNVERIFIED)):
        snap = _make_snap(
            "015736", "测试纯债", 78.0, "STRONG", is_stale=stale, qualification=qual
        )
        card_text, _ = format_check_summary(1, snap)
        brief_text = "\n".join(format_daily_briefing_chunks(_make_overview(), [({"id": 1, "min_score": 60.0}, snap, None)], []))
        for word in forbidden:
            assert word not in card_text
            assert word not in brief_text

    fresh_snap = _make_snap("015736", "测试纯债", 78.0, "STRONG")
    fresh_card, _ = format_check_summary(1, fresh_snap)
    assert "🟢适合配置" in fresh_card
    assert "配置建议" in fresh_card


def test_per_reason_hysteresis_allows_new_different_risk_reason(temp_db, monkeypatch):
    set_briefing_mode(1001, "smart", conn=temp_db)
    r = create_rule(
        1001, "007097", "汇添富中债1-3年国开债A", "rate_1_3y", True, 60.0,
        score=20.0, level="NEUTRAL", risk_flag=False, nav_date="2026-12-08",
        risk_reasons=(), conn=temp_db,
    )
    cur_snap_ref: list[BondSnapshot] = []

    monkeypatch.setattr(jobs, "async_is_trading_day", AsyncMock(return_value=True))
    monkeypatch.setattr(jobs, "async_ensure_macro_fresh", AsyncMock(return_value={"refreshed": False}))
    monkeypatch.setattr(jobs, "async_ensure_fund_fresh", AsyncMock(return_value={"cached": True}))
    monkeypatch.setattr(jobs, "load_yield_wide", lambda conn: object())
    monkeypatch.setattr(jobs, "prepare_macro_features", lambda w: object())
    monkeypatch.setattr(jobs, "extract_macro_overview", lambda m: _make_overview())
    monkeypatch.setattr(jobs, "load_fund_meta_row", lambda conn, code: {"name": "汇添富中债1-3年国开债A", "stock_pct": 0.0})
    monkeypatch.setattr(jobs, "load_fund_nav", lambda conn, code: SimpleNamespace(empty=False))
    monkeypatch.setattr(jobs, "evaluate_latest_snapshot", lambda **kwargs: cur_snap_ref[0])

    sent: list[str] = []

    async def fake_send(chat_id, text, **kwargs):
        sent.append(text)

    ctx = SimpleNamespace(bot=SimpleNamespace(send_message=fake_send), bot_data={})

    # 1. Neg-carry triggers initially
    cur_snap_ref.append(_make_snap(
        "007097", "汇添富中债1-3年国开债A", 19.0, "NEUTRAL", risk=True,
        bucket="rate_1_3y", bucket_label="1-3年政金/利率", bench_tenor="tsy_y3", tenor_label="3Y国债",
        carry_bps=-20.0, yield_vs_ma60_bps=-9.1, yield_3y_pct=0.05, credit_3y_bps=40.0,
        risk_reasons=("低估负Carry追高",),
    ))
    asyncio.run(jobs.daily_briefing_job(ctx))
    assert len(sent) == 1
    assert get_rule(r["id"], conn=temp_db)["alert_baseline_risk_reasons"] == "低估负Carry追高"

    # 2. Exits neg-carry buffer (-2 bps) while credit spread is 26 bps (in tight-credit buffer) -> must NOT retain neg-carry flag
    sent.clear()
    cur_snap_ref[0] = _make_snap(
        "007097", "汇添富中债1-3年国开债A", 28.0, "NEUTRAL", risk=False,
        bucket="rate_1_3y", bucket_label="1-3年政金/利率", bench_tenor="tsy_y3", tenor_label="3Y国债",
        carry_bps=12.0, yield_vs_ma60_bps=-2.0, yield_3y_pct=0.20, credit_3y_bps=26.0, yield_1y_pct=0.18,
    )
    asyncio.run(jobs.daily_briefing_job(ctx))
    assert sent == []
    assert get_rule(r["id"], conn=temp_db)["alert_baseline_risk_flag"] == 0
    assert get_rule(r["id"], conn=temp_db)["alert_baseline_risk_reasons"] == ""

    # 3. Credit spread drops to 23 bps -> new different reason MUST trigger smart alert!
    cur_snap_ref[0] = _make_snap(
        "007097", "汇添富中债1-3年国开债A", 24.0, "NEUTRAL", risk=True,
        bucket="rate_1_3y", bucket_label="1-3年政金/利率", bench_tenor="tsy_y3", tenor_label="3Y国债",
        carry_bps=12.0, yield_vs_ma60_bps=-2.0, yield_3y_pct=0.20, credit_3y_bps=23.0, yield_1y_pct=0.15,
        risk_reasons=("信用利差极度压缩",),
    )
    asyncio.run(jobs.daily_briefing_job(ctx))
    assert len(sent) == 1


def test_stale_snapshot_saves_when_score_or_diagnostics_change(temp_db, monkeypatch):
    set_briefing_mode(1001, "on", conn=temp_db)
    r = create_rule(
        1001, "015736", "长盛盛裕纯债D", "mid_long_credit", True, 60.0,
        score=65.0, level="MODERATE", risk_flag=False, nav_date="2026-12-01", conn=temp_db,
    )
    old_fresh = _make_snap("015736", "长盛盛裕纯债D", 65.0, "MODERATE", is_stale=False)
    save_snapshot(r["id"], 1001, old_fresh, conn=temp_db)

    stale_revised = _make_snap(
        "015736", "长盛盛裕纯债D", 50.0, "WATCH", is_stale=True,
        stale_reasons=("基金净值仍停留在 2026-12-01（待更新至 2026-12-02）",),
    )

    monkeypatch.setattr(jobs, "async_is_trading_day", AsyncMock(return_value=True))
    monkeypatch.setattr(jobs, "async_ensure_macro_fresh", AsyncMock(return_value={"refreshed": False}))
    monkeypatch.setattr(jobs, "async_ensure_fund_fresh", AsyncMock(return_value={"cached": True}))
    monkeypatch.setattr(jobs, "load_yield_wide", lambda conn: object())
    monkeypatch.setattr(jobs, "prepare_macro_features", lambda w: object())
    monkeypatch.setattr(jobs, "extract_macro_overview", lambda m: _make_overview())
    monkeypatch.setattr(jobs, "load_fund_meta_row", lambda conn, code: {"name": "长盛盛裕纯债D", "stock_pct": 0.0})
    monkeypatch.setattr(jobs, "load_fund_nav", lambda conn, code: SimpleNamespace(empty=False))
    monkeypatch.setattr(jobs, "evaluate_latest_snapshot", lambda **kwargs: stale_revised)

    ctx = SimpleNamespace(bot=SimpleNamespace(send_message=AsyncMock()), bot_data={})
    asyncio.run(jobs.daily_briefing_job(ctx))

    latest = get_latest_snapshot(r["id"], conn=temp_db)
    assert latest["score"] == 50.0
    count_before = temp_db.execute("SELECT COUNT(*) FROM bond_snapshots WHERE rule_id = ?", (r["id"],)).fetchone()[0]

    # Identical stale snapshot on a subsequent run MUST be deduplicated
    asyncio.run(jobs.daily_briefing_job(ctx))
    count_after = temp_db.execute("SELECT COUNT(*) FROM bond_snapshots WHERE rule_id = ?", (r["id"],)).fetchone()[0]
    assert count_after == count_before





def test_briefing_groups_only_matching_risks_and_keeps_individual_changes():
    items = []
    for i, carry, risk in [(1, -8, True), (2, -8, True), (3, -9, True), (4, -8, False)]:
        snap = _make_snap(
            f"{i:06d}", f"债基<{i}>", 20 + i, "NEUTRAL", risk=risk,
            carry_bps=carry, score_delta=i / 10, yield_vs_ma60_bps=-9,
        )
        items.append(({"id": i, "min_score": 60}, snap, "进入风险预警" if i == 1 else None))
    text = "\n".join(format_daily_briefing_chunks(None, items, []))
    assert text.count("利率偏低且倒挂") == 2
    assert text.count("[中长债]") == 3
    assert text.count("新增") == 1
    assert "21.0分</b> (+0.1) · 新增" in text
    for i in range(1, 5):
        assert text.count(f"债基&lt;{i}&gt;") == 1


def test_entry_status_consistent_across_threshold_risk_and_recovery():
    rule = {"id": 1, "min_score": 45, "alert_baseline_score": 44.9,
            "alert_baseline_level": "NEUTRAL", "alert_baseline_qual": QUAL_PURE_BOND}
    entry = _make_snap("001235", "甲", 45, "WATCH")
    blocked = _make_snap("015736", "乙", 81, "STRONG", risk=True)
    assert jobs.evaluate_smart_trigger(rule, entry) == "跨阈值达标"
    assert not _make_snap("001235", "甲", 45, "NEUTRAL").eligible(45)
    assert "⚪观望" in format_check_summary(1, entry, min_score=45.5)[0]
    assert "🔴暂缓买入" in format_check_summary(2, blocked, min_score=45)[0]
    text = "\n".join(format_daily_briefing_chunks(None, [
        (dict(rule, id=2), blocked, None), (rule, entry, None),
    ], []))
    assert "1 只适合配置" in text and "1 只暂缓买入" in text
    assert text.index("🟢适合配置") < text.index("🔴暂缓买入")
    rule.update(alert_baseline_risk_flag=1, alert_baseline_score=81, alert_baseline_level="STRONG")
    assert jobs.evaluate_smart_trigger(rule, entry) == "跨阈值达标"
    rule.update(alert_baseline_risk_flag=0, alert_baseline_score=45, alert_baseline_level="WATCH")
    assert jobs.evaluate_smart_trigger(rule, entry) is None
