import csv
import json
import re
import xml.dom.minidom as md

import numpy as np
import pytest

from driftscope.agent import RulePlanner, run_agent
from driftscope.device import Bug, DeviceConfig
from driftscope.experiment import BUG_PLAN, best_threshold
from driftscope.packet import DEFAULT_PREREG, make_packet, score_packet
from driftscope.report import build_baseline_view, build_report, fmt_ratio
from driftscope.sweep import gate, localize, make_variants


def make_report(engine, floors, kind, title="T"):
    cfg = DeviceConfig(make_variants(1, 8000)[0], (Bug(kind, BUG_PLAN[kind]),) if kind else ())
    ev = engine.evaluate(cfg)
    g = gate(floors, "regression", ev["regression"], engine.n_layers)
    loc = localize(floors, "regression", ev["regression"], g, engine.n_layers)
    agent = run_agent(engine, floors, "regression", cfg, g, loc, RulePlanner())
    return build_report(title, engine, floors, ev, "regression", agent), ev


def svgs_ok(html):
    for s in re.findall(r"<svg.*?</svg>", html, flags=re.S):
        md.parseString(s)
        assert "nan" not in s.lower() and "inf" not in s.lower()
    return len(re.findall(r"<svg", html))


def test_fail_report_has_verdict_charts_and_confirmed_cause(small_engine, small_floors):
    html, _ = make_report(small_engine, small_floors, "mask")
    assert "verdict fail" in html and "FAIL" in html
    assert svgs_ok(html) == 2
    assert "Confirmed by experiment" in html and "padding mask" in html


def test_pass_report_still_shows_a_chart(small_engine, small_floors):
    html, _ = make_report(small_engine, small_floors, None)
    assert "verdict pass" in html and svgs_ok(html) == 1 and "Confirmed by experiment" not in html


def test_titles_are_html_escaped(small_engine, small_floors):
    html, _ = make_report(small_engine, small_floors, None, title="<script>alert(1)</script>")
    assert "<script>alert(1)</script>" not in html and "&lt;script&gt;" in html


def test_baseline_view_shows_both_comparisons_and_no_verdict_or_key(small_engine, small_floors):
    _, ev = make_report(small_engine, small_floors, "mask")
    html = build_baseline_view("Case", small_engine, ev)
    assert "previous known-good build" in html and "cosine vs reference" in html
    assert "FAIL" not in html and "PASS" not in html and "Injected" not in html


def test_fmt_ratio():
    assert fmt_ratio(0.5) == "0.50x" and fmt_ratio(12.34) == "12.3x" and fmt_ratio(1234567) == "1,234,567x"


def test_best_threshold_separates_perfectly_when_possible():
    r = best_threshold([5, 6, 7], [1, 2, 3])
    assert r["tpr"] == 1.0 and r["far"] == 0.0 and 3 < r["threshold"] < 5
    r2 = best_threshold([1, 2, 3], [1, 2, 3])
    assert r2["J"] <= 0.0 + 1e-12


def test_packet_is_blinded_deterministic_and_balanced(tmp_path):
    k1 = make_packet(str(tmp_path / "a"), n_cal=8, log=lambda *_: None)
    k2 = make_packet(str(tmp_path / "b"), n_cal=8, log=lambda *_: None)
    assert k1 == k2                                          # same seed, same packet
    assert sorted(v["truth"] for v in k1.values()) == ["bug", "bug", "normal"]
    for i in (1, 2, 3):
        for view in ("view1_baseline", "view2_driftscope"):
            html = (tmp_path / "a" / f"case{i}_{view}.html").read_text(encoding="utf-8")
            assert "Injected" not in html and "Answer key" not in html
    # the DriftScope view agrees with the key: flagged exactly when a bug was planted
    for case, v in k1.items():
        assert v["driftscope_flagged"] == (v["truth"] == "bug")
    assert json.loads((tmp_path / "a" / "prereg.json").read_text()) == DEFAULT_PREREG


def _write(path, rows):
    with open(path, "w", newline="") as f:
        csv.writer(f).writerows(rows)


def test_scoring(tmp_path):
    key = {"case1": {"truth": "bug"}, "case2": {"truth": "normal"}, "case3": {"truth": "bug"}}
    json.dump(key, open(tmp_path / "key.json", "w"))
    json.dump(DEFAULT_PREREG, open(tmp_path / "prereg.json", "w"))
    rows = [["participant", "case", "view", "answer"]]
    for p in ("P1", "P2", "P3"):
        rows += [[p, "case1", "1", "normal"], [p, "case2", "1", "normal"], [p, "case3", "1", "unsure"]]   # 1/3 correct
        rows += [[p, "case1", "2", "bug"], [p, "case2", "2", "normal"], [p, "case3", "2", "bug"]]         # 3/3 correct
    _write(tmp_path / "r.csv", rows)
    _write(tmp_path / "f.csv", [["participant", "would_try", "clarity", "comments"],
                                ["P1", "yes", "5", ""], ["P2", "maybe", "4", ""], ["P3", "yes", "4", ""]])
    s = score_packet(tmp_path / "r.csv", tmp_path / "f.csv", tmp_path / "key.json", tmp_path / "prereg.json")
    assert s["n_participants_complete"] == 3
    assert s["accuracy_baseline_view"] == pytest.approx(1 / 3) and s["accuracy_driftscope_view"] == pytest.approx(1.0)
    assert s["share_all_correct_with_driftscope_view"] == 1.0 and s["share_would_try"] == pytest.approx(2 / 3)
    assert s["median_clarity"] == 4 and all(v for v in s["criteria"].values())


def test_scoring_rejects_bad_input_and_flags_missing_data(tmp_path):
    key = {"case1": {"truth": "bug"}}
    json.dump(key, open(tmp_path / "key.json", "w"))
    json.dump(DEFAULT_PREREG, open(tmp_path / "prereg.json", "w"))
    _write(tmp_path / "bad.csv", [["participant", "case", "view", "answer"], ["P1", "case1", "1", "maybe"]])
    with pytest.raises(ValueError):
        score_packet(tmp_path / "bad.csv", None, tmp_path / "key.json", tmp_path / "prereg.json")
    _write(tmp_path / "unk.csv", [["participant", "case", "view", "answer"], ["P1", "caseX", "1", "bug"]])
    with pytest.raises(ValueError):
        score_packet(tmp_path / "unk.csv", None, tmp_path / "key.json", tmp_path / "prereg.json")
    _write(tmp_path / "part.csv", [["participant", "case", "view", "answer"], ["P1", "case1", "1", "bug"]])  # no view 2
    s = score_packet(tmp_path / "part.csv", None, tmp_path / "key.json", tmp_path / "prereg.json")
    assert s["n_participants_complete"] == 0 and s["criteria"]["enough_participants"] is False
    assert s["criteria"]["p3_would_try"] is None            # not measurable, not silently "false"
