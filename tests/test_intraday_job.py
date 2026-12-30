"""Read-only afternoon reviews, including Telegram subscription and cutoff behavior."""
import asyncio
from datetime import datetime, timedelta
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pandas as pd
import pytest

from src import bond_data, database, intraday, jobs
from src.market import SHANGHAI_TZ
from src.scoring import QUAL_UNVERIFIED
from tests.test_handlers_and_jobs import _make_snap

NOW = datetime(2026, 12, 14, 14, 50, tzinfo=SHANGHAI_TZ)
PREV = "2026-12-11"


@pytest.fixture
def review(tmp_path, monkeypatch):
    conn = database.db_init(tmp_path / "review.db", admin_user_id=1001)
    database.set_briefing_mode(1001, "smart", conn=conn)
    clock = SimpleNamespace(now=lambda tz: NOW)
    monkeypatch.setattr(jobs, "datetime", clock)
    old = pd.Series({f"tsy_y{y}": 1.2 for y in (1, 3, 5, 10)})
    current = pd.Series(dict(old, tsy_y5=1.19, tsy_y5_pct_3y=0.4, tsy_y5_pct_1y=0.3,
                             tsy_y5_chg20_bps=0, tsy_y5_chg5_bps=0,
                             tsy_y5_vs_ma60_bps=-8.0, credit_3y_bps=47, fdr007=1.28,
                             fdr007_ma20=1.3))
    market = intraday.IntradayMarket(NOW - timedelta(minutes=3), NOW - timedelta(minutes=8),
                                      old, current)
    monkeypatch.setattr(jobs, "fetch_intraday_market", lambda *_: market)
    ctx = SimpleNamespace(bot=SimpleNamespace(send_message=AsyncMock()), bot_data={})
    yield conn, ctx, market, clock
    database.db_close()


def add(conn, score=61, threshold=60, uid=1001, code="001235", **kwargs):
    rule = database.create_rule(uid, code, "基金<A>", "mid_long_credit", True, threshold,
                                conn=conn)
    snap = _make_snap(code, "基金<A>", score, "MODERATE", nav_date=PREV, macro_date=PREV, **kwargs)
    database.save_snapshot(rule["id"], uid, snap, conn=conn)
    return rule["id"]


def test_review_honors_threshold_never_mutates_official_state(review):
    conn, ctx, market, _ = review
    add(conn)
    add(conn, threshold=65, code="007562")
    before = list(conn.iterdump())
    asyncio.run(jobs.intraday_briefing_job(ctx))
    assert list(conn.iterdump()) == before
    assert not ctx.bot_data
    ctx.bot.send_message.assert_awaited_once()
    text = ctx.bot.send_message.await_args.kwargs["text"]
    assert PREV in text and "1 只达标" in text and "基金&lt;A&gt;" in text
    assert "14:47" in text and "14:42" in text and "-1.0BP" in text
    assert "61.0分" in text and "可分批买" not in text


@pytest.mark.parametrize("mode", ["on", "smart", "off"])
def test_mode_and_unqualified_snapshots(review, mode):
    conn, ctx, _, _ = review
    database.set_briefing_mode(1001, mode, conn=conn)
    add(conn, threshold=70)
    add(conn, code="007562", is_stale=True)
    add(conn, code="007097", qualification=QUAL_UNVERIFIED)
    asyncio.run(jobs.intraday_briefing_job(ctx))
    if mode == "on":
        text = ctx.bot.send_message.await_args.kwargs["text"]
        assert "0 只达标" in text and "2 只缺少" in text
    else:
        ctx.bot.send_message.assert_not_awaited()


def test_new_risk_only_and_hysteresis(review):
    conn, ctx, market, _ = review
    rid = add(conn, score=25)
    market.current["tsy_y5_pct_3y"] = 0.12
    asyncio.run(jobs.intraday_briefing_job(ctx))
    text = ctx.bot.send_message.await_args.kwargs["text"]
    assert "新增风险 1 只" in text and "利率偏低且倒挂" in text
    database.update_rule_baseline(rid, 25, "NEUTRAL", True,
                                  risk_reasons=["低估负Carry追高"], conn=conn)
    asyncio.run(jobs.intraday_briefing_job(ctx))
    assert ctx.bot.send_message.await_count == 1
    market.current["credit_3y_bps"] = 23
    market.current["tsy_y5_pct_1y"] = 0.1
    asyncio.run(jobs.intraday_briefing_job(ctx))
    text = ctx.bot.send_message.await_args.kwargs["text"]
    assert "利差过窄" in text and "倒挂" not in text


def test_outdated_curve_cannot_confirm_or_trigger_risk(review, monkeypatch):
    conn, ctx, market, _ = review
    add(conn)
    market.current["tsy_y5_pct_3y"] = 0.01
    stale = intraday.IntradayMarket(NOW, NOW - timedelta(minutes=31), market.previous, market.current)
    monkeypatch.setattr(jobs, "fetch_intraday_market", lambda *_: stale)
    asyncio.run(jobs.intraday_briefing_job(ctx))
    text = ctx.bot.send_message.await_args.kwargs["text"]
    assert "适合配置" not in text
    assert "未完成风险复核" in text and "无新增" not in text and "倒挂" not in text


@pytest.mark.parametrize("event", ["cutoff", "disable", "pause"])
def test_recheck_after_fetch(review, monkeypatch, event):
    conn, ctx, market, clock = review
    rid = add(conn)

    def fetch(*_):
        if event == "cutoff":
            clock.now = lambda tz: NOW.replace(hour=15)
        elif event == "disable":
            database.set_briefing_mode(1001, "off", conn=conn)
        else:
            database.set_rule_active(rid, False, conn=conn)
        return market

    monkeypatch.setattr(jobs, "fetch_intraday_market", fetch)
    asyncio.run(jobs.intraday_briefing_job(ctx))
    ctx.bot.send_message.assert_not_awaited()


def test_funding_must_match_date(monkeypatch):
    monkeypatch.setattr(bond_data.ak, "interest_rate_repo_hist_cm",
                        lambda **kw: pd.DataFrame({"date": [PREV], "FDR007": [1.28]}))
    with pytest.raises(ValueError, match="FDR007"):
        bond_data.fetch_fdr007(NOW.date())


def test_non_trading_day_does_not_fetch(review, monkeypatch):
    conn, ctx, _, clock = review
    add(conn)
    clock.now = lambda tz: NOW.replace(day=13)
    monkeypatch.setattr(jobs, "fetch_intraday_market", lambda *_: pytest.fail("unexpected fetch"))
    asyncio.run(jobs.intraday_briefing_job(ctx))
    ctx.bot.send_message.assert_not_awaited()


def test_large_group_keeps_shared_warning_on_continuations(review):
    _, _, market, _ = review
    reasons = ("信用利差极度压缩",)
    items = [intraday.Review(i, "基金<A>", "mid_long_credit", 60, True, reasons, reasons)
             for i in range(200)]
    chunks = jobs.format_intraday_chunks(PREV, market, items, 0)
    assert len(chunks) > 1
    assert sum(chunk.count("基金&lt;A&gt;") for chunk in chunks) == 200
    for chunk in chunks:
        assert len(chunk) <= 3800 and PREV in chunk
        if "基金" in chunk:
            assert chunk.count("利差过窄") == 1


@pytest.mark.parametrize("configured,expected", [("14:50", ["22:00", "14:50"]), ("", ["22:00"])])
def test_schedule_is_independent_of_nightly_job(monkeypatch, configured, expected):
    from unittest.mock import MagicMock
    from src import main

    monkeypatch.setattr(main, "validate_config", lambda: None)
    monkeypatch.setattr(main, "db_init", lambda: None)
    monkeypatch.setattr(main, "INTRADAY_TIME", configured)
    monkeypatch.setattr(main, "BRIEFING_TIMES_STR", "22:00")
    builder = MagicMock()
    monkeypatch.setattr(main.Application, "builder", lambda: builder)
    app = builder.token().post_init().post_shutdown().build()
    main.main()
    calls = app.job_queue.run_daily.call_args_list
    assert [call.kwargs["time"].strftime("%H:%M") for call in calls] == expected
    assert all(call.kwargs["time"].tzinfo == SHANGHAI_TZ for call in calls)
    assert calls[0].args[0] is jobs.daily_briefing_job
    if configured:
        assert calls[1].args[0] is jobs.intraday_briefing_job


def test_incomplete_review_preserves_eligible_score_and_other_risk_checks(review):
    conn, ctx, market, _ = review
    invalid = add(conn)
    conn.execute("UPDATE bond_snapshots SET breakdown_json='{' WHERE rule_id=?", (invalid,))
    rid = add(conn, code="007562", nav_rsi14=None)
    asyncio.run(jobs.intraday_briefing_job(ctx))
    text = ctx.bot.send_message.await_args.kwargs["text"]
    assert "1 只中 1 只达标" in text and "另有 1 只缺少" in text
    assert "适合配置" not in text
    assert "RSI 不足" in text and f"#{rid}" in text and "无新增" not in text
    market.current["tsy_y5_pct_3y"] = 0.01
    asyncio.run(jobs.intraday_briefing_job(ctx))
    assert "新增风险 1 只" in ctx.bot.send_message.await_args.kwargs["text"]


def test_mixed_risks_in_one_bucket_identify_affected_rules(review):
    _, _, market, _ = review
    items = [
        intraday.Review(11, "甲", "mid_long_credit", 21, False, ("利率急下过热",), ()),
        intraday.Review(12, "乙", "mid_long_credit", 21, False, (), ()),
    ]
    text = jobs.format_intraday_chunks(PREV, market, items, 0)[0]
    assert "风险编号 #11" in text and "#12" not in text


def test_asia_bond_upgrade_keeps_previous_close_usable(review):
    conn, _, market, _ = review
    rid = add(conn, code="001021")
    other = add(conn)
    manual = add(conn, uid=1002, code="001021", bucket="rate_long")
    conn.execute("UPDATE bond_rules SET bucket='rate_long' WHERE id=?", (manual,))
    conn.execute("PRAGMA user_version = 0")
    conn.commit()

    database.init_schema(conn)
    rule = database.get_rule(rid, conn=conn)
    assert rule["bucket"] == "mid_long_rate"
    assert database.get_rule(other, conn=conn)["bucket"] == "mid_long_credit"
    assert database.get_rule(manual, conn=conn)["bucket"] == "rate_long"
    reviews = jobs._intraday_reviews(conn, [rule], PREV, market)
    assert [item.bucket for item in reviews] == ["mid_long_rate"]

    # Explicit choices after upgrading survive restarts.
    conn.execute("UPDATE bond_rules SET bucket='mid_long_credit' WHERE id=?", (rid,))
    conn.commit()
    database.init_schema(conn)
    assert database.get_rule(rid, conn=conn)["bucket"] == "mid_long_credit"


@pytest.mark.parametrize("code,tenor", [("001235", "tsy_y5"), ("001021", "tsy_y3")])
def test_asia_bond_upgrade_rejects_unrelated_bucket_mismatch(review, code, tenor):
    conn, _, market, _ = review
    rid = add(conn, code=code, bench_tenor=tenor)
    rule = database.get_rule(rid, conn=conn)
    rule["bucket"] = "mid_long_rate"
    assert jobs._intraday_reviews(conn, [rule], PREV, market) == []


def test_intraday_knife_veto_and_legacy_uncapped_snapshot(review):
    conn, ctx, market, _ = review
    rid = add(conn, threshold=45)
    rule = database.get_rule(rid, conn=conn)
    market.current["tsy_y5_chg20_bps"] = 15.1
    asyncio.run(jobs.intraday_briefing_job(ctx))
    text = ctx.bot.send_message.await_args.kwargs["text"]
    assert "防接飞刀" in text and "🔴暂缓买入" in text and "🟢适合配置" not in text
    market.current["tsy_y5_chg20_bps"] = 15
    assert jobs._intraday_reviews(conn, [rule], PREV, market)[0].risks == ()
    conn.execute("""UPDATE bond_snapshots SET breakdown_json =
                 json_set(breakdown_json, '$.nav_ret5_bps', -21, '$.yield_chg5_bps', 3)""")
    assert not jobs._intraday_reviews(conn, [rule], PREV, market)[0].eligible
    conn.execute("UPDATE bond_snapshots SET breakdown_json = json_remove(breakdown_json, '$.nav_ret5_bps')")
    assert jobs._intraday_reviews(conn, [rule], PREV, market) == []
