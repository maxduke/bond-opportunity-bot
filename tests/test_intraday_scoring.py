"""Offline checks for the isolated intraday research CLI."""
from datetime import date, datetime, time

import pandas as pd
import pytest

from scripts import analyze_intraday_scoring as study
from tests.test_scoring import _make_nav, _make_synthetic_macro


DAY = date(2026, 12, 14)


def test_curve_observation_and_interpolated_point():
    data = {"date": str(DAY), "time": "14:22", "data": [
        ["", "", "", "3.0", "", "1.2", "1.1", "1.0"],
        ["1.2", "1.15", "1.1", "3.0", "", "", "", ""],
    ]}
    stamp, values = study.parse_curve({"data": data}, DAY, time(14, 50))
    assert stamp.time() == time(14, 22)
    assert values == {3: 1.1}
    with pytest.raises(ValueError):
        study.parse_curve({"data": data}, DAY, time(14, 21))
    with pytest.raises(ValueError):
        study.parse_curve({"data": data}, date(2026, 12, 15), time(14, 50))


def test_futures_exclude_stale_quotes_and_compare_same_contract():
    fields = ["0"] * 38
    fields[3], fields[36], fields[37] = "109.25", str(DAY), "14:49:58"
    text = 'var hq_str_nf_T2703="' + ",".join(fields) + '";'
    quotes = study.parse_futures(text, DAY, time(14, 50))
    assert not study.parse_futures(text, date(2026, 12, 15), time(14, 50))
    sample = {"futures": quotes, "curves": {"tsy": {"yields": {"10": 1.52}}}}
    close = {"date": DAY, "tsy_y10_obs_date": DAY, "tsy_y10": 1.51}
    prior = {"T2703": {"price": 109.2, "time": "14:45:00"}}
    assert study.futures_check(prior, sample, close)["T2703"]["inverse_direction"]
    assert not study.futures_check(quotes, sample, close)


def test_no_same_day_nav_or_close_leak_and_no_stale_fallback():
    wide = _make_synthetic_macro()
    nav = _make_nav(wide.date)
    day, prev = wide.date.iloc[-1].date(), wide.date.iloc[-2].date()
    curves = {"tsy": {"yields": {1: 1.1, 3: 1.2, 5: 1.3, 10: 1.5}}, "mtn": {"yields": {3: 1.6}}}
    macro = study.intraday_features(wide, day, prev, curves, 1.28)
    assert macro.iloc[-1].tsy_y3 == 1.2
    assert macro.iloc[-1].fdr007 == 1.28
    expected = study.score("004155", nav.iloc[:-1], macro, day, prev)
    nav.loc[nav.index[-1], "reinvested_nav"] = 0.2
    saved = nav.copy()
    assert study.score("004155", nav, macro, day, prev) == expected
    pd.testing.assert_frame_equal(nav, saved)
    with pytest.raises(ValueError, match="净值"):
        study.score("004155", nav.iloc[:-2], macro, day, prev)
    with pytest.raises(ValueError, match="曲线"):
        study.score("004155", nav, macro.iloc[:-1], day, day)
    del curves["mtn"]["yields"][3]
    with pytest.raises(ValueError, match="曲线点"):
        study.intraday_features(wide, day, prev, curves, 1.28)


def test_metrics_ignore_missing_and_count_threshold_crossings():
    a = dict(score=60.1, hit=True, risk=False)
    b = dict(score=59.9, hit=False, risk=True)
    rows = study.comparison({"a": a, "b": b, "c": a}, {"a": b, "b": a})
    assert study.summarize(list(rows.values())) == dict(
        n=2, mae=0.2, max_error=0.2, false_hits=1, misses=1, risk_agreement=0)
    assert study.summarize([]) == {"n": 0}


def test_report_separates_replay_and_uses_latest_retry(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(study, "STORE", tmp_path)
    for mode in ("live", "replay"):
        folder = tmp_path / mode / str(DAY) / "sample"
        folder.mkdir(parents=True)
        study.write(folder / "inputs.json", dict(day=str(DAY), requested="14:50:10"))
        study.write(folder / "estimate.json", {})
        study.write(folder / "compare-1.json", dict(rows={}))
        if mode == "live":
            row = dict(estimate=59, error=1, false_hit=False, missed=True, risk_match=True)
            study.write(folder / "compare-2.json", dict(rows={"a": row}))
    study.report("live", time(14, 50))
    assert "'misses': 1" in capsys.readouterr().out
    study.report("replay", time(14, 50))
    assert "'n': 0" in capsys.readouterr().out


def test_live_rejects_after_cutoff_before_network(monkeypatch):
    monkeypatch.setattr(study, "now", lambda: datetime(2026, 12, 14, 15, tzinfo=study.SHANGHAI_TZ))
    with pytest.raises(ValueError, match="15:00"):
        study.capture(None, DAY, None, None)


def test_capture_then_compare_preserves_estimate_when_futures_unavailable(tmp_path, monkeypatch):
    import json

    wide = _make_synthetic_macro()
    nav = _make_nav(wide.date)
    day = wide.date.iloc[-1].date()
    monkeypatch.setattr(study, "STORE", tmp_path)
    monkeypatch.setattr(study, "DEFAULT_IMPORT_PRESETS", ("004155",))
    monkeypatch.setattr(study, "previous_day", lambda _: wide.date.iloc[-2].date())
    monkeypatch.setattr(study, "now", lambda: datetime.combine(day, time(14, 50), study.SHANGHAI_TZ))
    monkeypatch.setattr(study.data, "ensure_macro_fresh", lambda *a, **kw: None)
    monkeypatch.setattr(study.data, "fetch_and_cache_fund", lambda *a, **kw: None)
    monkeypatch.setattr(study.data, "load_yield_wide", lambda db: wide)
    monkeypatch.setattr(study.data, "load_fund_nav", lambda db, code: nav)

    def fake_get(url, **kwargs):
        if url != study.CFETS:
            raise study.requests.Timeout("futures unavailable")
        assert kwargs["params"]["qttntime"] == ""
        points = [["", "", "", str(t), "", "", "1.5"] for t in (1, 3, 5, 10)]
        r = study.requests.Response()
        r.status_code = 200
        r._content = json.dumps({"data": {"date": str(day), "time": "14:22", "data": points}}).encode()
        return r

    monkeypatch.setattr(study.requests, "get", fake_get)
    db = study.data.init_db(tmp_path / "research.db")
    try:
        db.execute("INSERT INTO repo_rates(date,fdr007) VALUES(?,?)", (str(day), 1.28))
        study.capture(db, day, None, "2703")
        path = next(tmp_path.glob("live/*/*/estimate.json"))
        before = path.read_bytes()
        inputs = json.loads((path.parent / "inputs.json").read_text())
        assert inputs["curves"]["tsy"]["lag_min"] == 28
        assert "futures" in inputs["errors"]
        study.compare(db, day, "live")
        assert path.read_bytes() == before
        report = json.loads(next(path.parent.glob("compare-*.json")).read_text())
        assert report["summary"]["n"] == 1
        assert db.execute("SELECT count(*) FROM bond_snapshots").fetchone()[0] == 0
    finally:
        db.close()
