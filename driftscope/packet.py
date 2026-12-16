"""Participant packet for the validation experiment, and a scorer for the responses.

make:   python -m driftscope.packet make --out packet --bugs norm rope
score:  python -m driftscope.packet score --responses r.csv --followup f.csv --key packet/answer_key.json --prereg experiment/prereg.json

Design: every participant sees the same three blinded cases (two with a planted bug, one clean).
Part 1 shows what engineers use today (layer-by-layer comparison tables). Part 2 shows the
DriftScope report. Participants classify each case in both parts. Everything else is fixed
before any participant is contacted (see experiment/PREREGISTRATION.md).
"""
import argparse
import csv
import json
import os
import random
import statistics

from .agent import RulePlanner, run_agent
from .device import OPS, Bug, DeviceConfig
from .experiment import BUG_PLAN
from .model import ModelConfig
from .report import build_baseline_view, build_report
from .sweep import Engine, calibrate, gate, localize, make_variants

PACKET_VARIANT_SEED_BASE = 40000
ANSWERS = ("bug", "normal", "unsure")

DEFAULT_PREREG = {
    "min_participants": 3,
    "p1_share_all_correct_with_driftscope_view": 0.6,
    "p2_accuracy_gain_driftscope_over_baseline": 0.2,
    "p3_share_would_try_on_own_system": 0.4,
    "p4_median_clarity_rating_at_least": 4,
    "note": "Edit these numbers BEFORE contacting any participant, then do not change them.",
}

FORM_MD = """# Feedback request: reading numerical test reports (about 10 minutes)

Thank you for helping with a university course project (EE 59900 AX). Your answers will be reported
anonymously by role and company type only. Please do not include anything confidential. Nothing here
involves your employer's data: all cases come from a small simulated accelerator.

**Background.** A software release for an AI accelerator is tested by comparing its numerical outputs
with a reference. Small differences are normal (rounding), but some differences are real bugs.
For each case below, decide which it is.

## Part 1: today's view
Open `case1_view1_baseline.html`, `case2_view1_baseline.html`, `case3_view1_baseline.html` (any order).
For each case answer: **Does this release candidate have a real bug, or only normal numerical variation?**
Answer `bug`, `normal`, or `unsure`.

## Part 2: a different report
Now open `case1_view2_driftscope.html`, `case2_view2_driftscope.html`, `case3_view2_driftscope.html`.
Answer the same question for each case again. It is fine if your answer changes.

## Part 3: a few questions
1. Would you try a report like Part 2 on your own system? `yes`, `maybe`, or `no`. What would it need to do for you to trust it?
2. How clear was the Part 2 report? 1 (confusing) to 5 (very clear).
3. How do you decide today whether a numerical difference is a bug or normal, and roughly how much time does that take?
4. Could such a tool run inside your company, or does it need to? Who would decide to adopt it?

Please send answers by reply, or fill in `responses_template.csv` and `followup_template.csv`. Thank you!
"""

RESEARCHER_README = """# Researcher notes (do NOT send this file or answer_key.json to participants)

1. Edit `prereg.json` (success criteria) and lock it before contacting anyone. Write the date here: ______
2. Send participants: the six `case*_view*.html` files and `participant_form.md`. Nothing else.
3. Each participant answers 6 classifications (3 cases x 2 views) plus the follow-up questions.
4. Fill `responses.csv` (columns: participant, case, view, answer) and `followup.csv`
   (participant, would_try, clarity, comments). Use anonymous IDs (P1, P2, ...), never names.
5. Score: `python -m driftscope.packet score --responses responses.csv --followup followup.csv --key answer_key.json --prereg prereg.json`

Known limitations to state in your report: participants always see Part 1 before Part 2 (a learning effect
can inflate Part 2 accuracy); the cases are simulated; the sample is small; Part 1 deliberately shows only
the comparison tables engineers use today, without a verdict.
"""


def make_packet(out_dir, bugs=("norm", "rope"), mode="regression", order_seed=7, model_seed=0, n_cal=32, log=print):
    for b in bugs:
        if b not in OPS:
            raise ValueError(f"unknown bug {b!r}")
    os.makedirs(out_dir, exist_ok=True)
    eng = Engine(ModelConfig(seed=model_seed))
    log(f"Calibrating from {n_cal} harmless variations ...")
    floors, _ = calibrate(eng, make_variants(n_cal, 1))
    cases = [(b, PACKET_VARIANT_SEED_BASE + i) for i, b in enumerate(bugs)] + [(None, PACKET_VARIANT_SEED_BASE + len(bugs))]
    random.Random(order_seed).shuffle(cases)
    key = {}
    for i, (kind, vseed) in enumerate(cases, 1):
        cid = f"case{i}"
        bugs_cfg = () if kind is None else (Bug(kind, BUG_PLAN[kind]),)
        cfg = DeviceConfig(make_variants(1, vseed)[0], bugs_cfg)
        ev = eng.evaluate(cfg)
        g = gate(floors, mode, ev[mode], eng.n_layers)
        loc = localize(floors, mode, ev[mode], g, eng.n_layers)
        agent = run_agent(eng, floors, mode, cfg, g, loc, RulePlanner())
        with open(os.path.join(out_dir, f"{cid}_view1_baseline.html"), "w", encoding="utf-8") as f:
            f.write(build_baseline_view(f"Case {i}: release candidate comparison", eng, ev))
        with open(os.path.join(out_dir, f"{cid}_view2_driftscope.html"), "w", encoding="utf-8") as f:
            f.write(build_report(f"Case {i}: release candidate report", eng, floors, ev, mode, agent))
        key[cid] = {"truth": "normal" if kind is None else "bug", "kind": kind,
                    "layer": None if kind is None else BUG_PLAN[kind],
                    "driftscope_flagged": loc is not None, "driftscope_status": agent.status}
        log(f"{cid}: truth={key[cid]['truth']} ({kind}); DriftScope flagged={loc is not None}")
    with open(os.path.join(out_dir, "answer_key.json"), "w") as f:
        json.dump(key, f, indent=2)
    with open(os.path.join(out_dir, "participant_form.md"), "w", encoding="utf-8") as f:
        f.write(FORM_MD)
    with open(os.path.join(out_dir, "RESEARCHER_README.md"), "w", encoding="utf-8") as f:
        f.write(RESEARCHER_README)
    with open(os.path.join(out_dir, "prereg.json"), "w") as f:
        json.dump(DEFAULT_PREREG, f, indent=2)
    with open(os.path.join(out_dir, "responses_template.csv"), "w", newline="") as f:
        csv.writer(f).writerows([["participant", "case", "view", "answer"], ["P1", "case1", "1", "bug"]])
    with open(os.path.join(out_dir, "followup_template.csv"), "w", newline="") as f:
        csv.writer(f).writerows([["participant", "would_try", "clarity", "comments"], ["P1", "maybe", "4", "needs on-prem"]])
    return key


def _read_csv(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def score_packet(responses_csv, followup_csv, key_json, prereg_json):
    key = json.load(open(key_json))
    prereg = json.load(open(prereg_json))
    rows = _read_csv(responses_csv)
    follow = _read_csv(followup_csv) if followup_csv else []

    by = {}   # (participant, view) -> {case: correct?}
    for r in rows:
        p, case, view = r["participant"].strip(), r["case"].strip().lower(), str(r["view"]).strip()
        ans = r["answer"].strip().lower()
        if case not in key:
            raise ValueError(f"unknown case {case!r}")
        if view not in ("1", "2"):
            raise ValueError(f"view must be 1 or 2, got {view!r}")
        if ans not in ANSWERS:
            raise ValueError(f"answer must be one of {ANSWERS}, got {ans!r}")
        by.setdefault((p, view), {})[case] = (ans == key[case]["truth"])

    participants = sorted({p for p, _ in by})
    n_cases = len(key)
    complete = [p for p in participants if len(by.get((p, "1"), {})) == n_cases and len(by.get((p, "2"), {})) == n_cases]

    def acc(view):
        vals = [sum(by[(p, view)].values()) / n_cases for p in complete]
        return statistics.mean(vals) if vals else float("nan")

    acc1, acc2 = acc("1"), acc("2")
    all_correct_2 = (sum(1 for p in complete if all(by[(p, "2")].values())) / len(complete)) if complete else float("nan")
    would = [f["would_try"].strip().lower() for f in follow if f.get("would_try", "").strip()]
    share_try = (sum(1 for w in would if w == "yes") / len(would)) if would else float("nan")
    clar = [float(f["clarity"]) for f in follow if f.get("clarity", "").strip()]
    med_clar = statistics.median(clar) if clar else float("nan")

    def ok(cond):
        return bool(cond) if cond == cond else None   # NaN -> None (not measurable)

    result = {
        "n_participants_complete": len(complete),
        "accuracy_baseline_view": acc1, "accuracy_driftscope_view": acc2,
        "accuracy_gain": acc2 - acc1 if complete else float("nan"),
        "share_all_correct_with_driftscope_view": all_correct_2,
        "share_would_try": share_try, "median_clarity": med_clar,
        "criteria": {
            "enough_participants": len(complete) >= prereg["min_participants"],
            "p1_share_all_correct": ok(all_correct_2 >= prereg["p1_share_all_correct_with_driftscope_view"]) if complete else None,
            "p2_accuracy_gain": ok((acc2 - acc1) >= prereg["p2_accuracy_gain_driftscope_over_baseline"]) if complete else None,
            "p3_would_try": ok(share_try >= prereg["p3_share_would_try_on_own_system"]) if would else None,
            "p4_clarity": ok(med_clar >= prereg["p4_median_clarity_rating_at_least"]) if clar else None,
        },
    }
    return result


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("make")
    m.add_argument("--out", default="packet")
    m.add_argument("--bugs", nargs="+", default=["norm", "rope"], choices=list(OPS))
    m.add_argument("--mode", choices=["parity", "regression"], default="regression")
    m.add_argument("--order-seed", type=int, default=7)
    s = sub.add_parser("score")
    s.add_argument("--responses", required=True)
    s.add_argument("--followup", default=None)
    s.add_argument("--key", required=True)
    s.add_argument("--prereg", required=True)
    a = ap.parse_args(argv)
    if a.cmd == "make":
        make_packet(a.out, tuple(a.bugs), a.mode, a.order_seed)
        print(f"Packet written to {a.out}/ (send only the case*.html files and participant_form.md)")
    else:
        print(json.dumps(score_packet(a.responses, a.followup, a.key, a.prereg), indent=2))


if __name__ == "__main__":
    main()
