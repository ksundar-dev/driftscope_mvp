"""Full evaluation of the method on planted bugs.

Everything that could be tuned (k, delta, number of calibration variants) is fixed before the
bug builds are generated and was chosen using clean builds only. Bug and clean builds use
random seeds that were never used in calibration or exploration.

Usage:  python -m driftscope.experiment --out results --model-seeds 0 1 2
"""
import argparse
import csv
import json
import os
import platform
import time

import numpy as np

from .agent import RulePlanner, make_planner, run_agent
from .device import Bug, DeviceConfig
from .model import ModelConfig
from .report import build_baseline_view, build_report
from .sweep import (COMPARATORS, Engine, calibrate, fixed_scores, gate, localize, make_variants,
                    release_flagged)

# kind -> layer in which the bug is injected (ground truth for localization)
BUG_PLAN = {"norm": 1, "softmax": 2, "kv_cache": 0, "rope": 3, "mask": 2}
# kind -> first token position at which the bug can matter (ground truth for onset), where defined
EXPECTED_ONSET = {"rope": 192}
ONSET_TOLERANCE = 8

CLEAN_SEED_BASE = 20000
BUG_SEED_BASE = 30000


def run_one_seed(model_seed, n_cal, n_bug, n_clean, k, delta, planner_kind, model_name, out_dir, log):
    t0 = time.time()
    eng = Engine(ModelConfig(seed=model_seed))
    floors, cal_evals = calibrate(eng, make_variants(n_cal, 1), k=k, delta=delta)
    cal_scores = [fixed_scores(e, eng.n_layers) for e in cal_evals]
    # A-priori global thresholds from the same known-good builds: max score seen x (1 + delta)
    cal_thr = {name: max(c[name] for c in cal_scores) * (1.0 + delta) for name in cal_scores[0]}
    log(f"[seed {model_seed}] calibrated {n_cal} variants in {time.time() - t0:.0f}s")

    records = []
    examples = {}

    def process(kind, draw, variant):
        bugs = () if kind is None else (Bug(kind, BUG_PLAN[kind]),)
        cfg = DeviceConfig(variant, bugs)
        ev = eng.evaluate(cfg)
        rec = {"model_seed": model_seed, "kind": kind or "clean", "draw": draw, "variant_seed": variant.seed,
               "variant_chunk": variant.chunk, "variant_block": variant.softmax_block}
        sc = fixed_scores(ev, eng.n_layers)
        rec.update(sc)
        rec["cos_cal_flag"] = bool(sc["cos_deficit"] > cal_thr["cos_deficit"])
        rec["rel_cal_flag"] = bool(sc["rel_vs_good"] > cal_thr["rel_vs_good"])
        rec["effect_vs_good"] = max(float(res["rel"][-1]) for res in ev["regression"].values())
        for comp in COMPARATORS:
            g = gate(floors, comp, ev[comp], eng.n_layers)
            loc = localize(floors, comp, ev[comp], g, eng.n_layers)
            rec[f"{comp}_flagged"] = release_flagged(g)
            rec[f"{comp}_n_flagged"] = sum(v["flagged"] for v in g.values())
            rec[f"{comp}_setting_flags"] = {s.label(): bool(v["flagged"]) for s, v in g.items()}
            rec[f"{comp}_max_ratio"] = max(v["ratio_max"] for v in g.values())
            rec[f"{comp}_loc_layer"] = None if loc is None else loc["first_layer"]
            rec[f"{comp}_loc_onset"] = None if loc is None else loc["onset_position"]
            planner, explain = make_planner(planner_kind, model_name)
            agent = run_agent(eng, floors, comp, cfg, g, loc, planner, explain)
            rec[f"{comp}_agent_status"] = agent.status
            rec[f"{comp}_agent_op"] = agent.cause_op
            rec[f"{comp}_agent_layer"] = agent.cause_layer
            rec[f"{comp}_agent_stage1_runs"] = agent.n_stage1
            if draw == 0 and out_dir and model_seed == 0:
                examples[(kind or "clean", comp)] = build_report(
                    f"Example: {'clean build' if kind is None else 'planted bug: ' + kind}",
                    eng, floors, ev, comp, agent,
                    truth_note=("No bug injected." if kind is None else f"Injected bug: {kind} in layer {BUG_PLAN[kind]}."))
                if comp == "parity":
                    examples[(kind or "clean", "baseline")] = build_baseline_view(
                        f"Example: {'clean build' if kind is None else 'planted bug: ' + kind} (baseline view)", eng, ev)
        records.append(rec)

    for i, v in enumerate(make_variants(n_clean, CLEAN_SEED_BASE)):
        process(None, i, v)
    log(f"[seed {model_seed}] {n_clean} clean builds done at {time.time() - t0:.0f}s")
    for j, kind in enumerate(BUG_PLAN):
        for i, v in enumerate(make_variants(n_bug, BUG_SEED_BASE + 1000 * j)):
            process(kind, i, v)
        log(f"[seed {model_seed}] bug '{kind}' done at {time.time() - t0:.0f}s")

    if out_dir:
        rep_dir = os.path.join(out_dir, "reports")
        os.makedirs(rep_dir, exist_ok=True)
        for (kind, comp), html in examples.items():
            with open(os.path.join(rep_dir, f"{kind}_{comp}.html"), "w", encoding="utf-8") as f:
                f.write(html)
    return records


def best_threshold(bug_scores, clean_scores):
    """Hindsight-optimal fixed threshold for 'flag if score > t' (maximizes TPR - FAR)."""
    vals = sorted(set(bug_scores) | set(clean_scores))
    cands = [vals[0] - 1e-12] + [(a + b) / 2 for a, b in zip(vals[:-1], vals[1:])] + [vals[-1] + 1e-12]
    bs, cs = np.asarray(bug_scores), np.asarray(clean_scores)
    best = None
    for t in cands:
        tpr, far = float((bs > t).mean()), float((cs > t).mean())
        key = (tpr - far, -far, t)
        if best is None or key > best[0]:
            best = (key, t, tpr, far)
    return {"threshold": best[1], "tpr": best[2], "far": best[3], "J": best[2] - best[3]}


def rate(xs):
    xs = list(xs)
    return float(np.mean(xs)) if xs else float("nan")


def summarize(records, cfg):
    kinds = list(BUG_PLAN)
    clean = [r for r in records if r["kind"] == "clean"]
    bugs = [r for r in records if r["kind"] != "clean"]
    s = {"config": cfg, "n_clean_builds": len(clean), "n_bug_builds": len(bugs), "gate": {}, "baselines": {},
         "localization": {}, "agent": {}, "effect_size_vs_good": {}}

    for kind in kinds:
        rs = [r for r in bugs if r["kind"] == kind]
        s["effect_size_vs_good"][kind] = float(np.median([r["effect_vs_good"] for r in rs]))

    for comp in COMPARATORS:
        g = {"far": rate(r[f"{comp}_flagged"] for r in clean),
             "far_setting_level": rate(f for r in clean for f in r[f"{comp}_setting_flags"].values()),
             "tpr": {k: rate(r[f"{comp}_flagged"] for r in bugs if r["kind"] == k) for k in kinds},
             "setting_flag_rates": {}}
        g["tpr_pooled"] = rate(r[f"{comp}_flagged"] for r in bugs)
        g["J"] = g["tpr_pooled"] - g["far"]
        g["kinds_detected_80"] = sum(1 for k in kinds if g["tpr"][k] >= 0.8)
        for k in kinds:
            rs = [r for r in bugs if r["kind"] == k]
            labels = list(rs[0][f"{comp}_setting_flags"].keys())
            g["setting_flag_rates"][k] = {lab: rate(r[f"{comp}_setting_flags"][lab] for r in rs) for lab in labels}
        s["gate"][comp] = g

        loc = {"layer_exact": {}, "layer_within_1": {}, "onset_ok": {}}
        ag = {"cause_correct": {}, "layer_correct": {}, "mean_stage1_runs": {}}
        for k in kinds:
            fl = [r for r in bugs if r["kind"] == k and r[f"{comp}_flagged"]]
            loc["layer_exact"][k] = rate(r[f"{comp}_loc_layer"] == BUG_PLAN[k] for r in fl) if fl else None
            loc["layer_within_1"][k] = rate(abs(r[f"{comp}_loc_layer"] - BUG_PLAN[k]) <= 1 for r in fl) if fl else None
            if k in EXPECTED_ONSET and fl:
                loc["onset_ok"][k] = rate(r[f"{comp}_loc_onset"] is not None and
                                          abs(r[f"{comp}_loc_onset"] - EXPECTED_ONSET[k]) <= ONSET_TOLERANCE for r in fl)
            ag["cause_correct"][k] = rate(r[f"{comp}_agent_op"] == k for r in fl) if fl else None
            ag["layer_correct"][k] = rate(r[f"{comp}_agent_layer"] == BUG_PLAN[k] for r in fl) if fl else None
            ag["mean_stage1_runs"][k] = rate(r[f"{comp}_agent_stage1_runs"] for r in fl) if fl else None
        allfl = [r for r in bugs if r[f"{comp}_flagged"]]
        loc["layer_exact_pooled"] = rate(r[f"{comp}_loc_layer"] == BUG_PLAN[r["kind"]] for r in allfl) if allfl else None
        ag["cause_correct_pooled"] = rate(r[f"{comp}_agent_op"] == r["kind"] for r in allfl) if allfl else None
        ag["layer_correct_pooled"] = rate(r[f"{comp}_agent_layer"] == BUG_PLAN[r["kind"]] for r in allfl) if allfl else None
        s["localization"][comp] = loc
        s["agent"][comp] = ag

    # Fixed-threshold baselines
    for name, label in (("cos_deficit", "cosine vs reference (flag if cosine < T)"),
                        ("rel_vs_good", "relative error vs last-known-good (flag if > T)")):
        bs = [r[name] for r in bugs]
        cs = [r[name] for r in clean]
        entry = {"description": label, "best_hindsight": best_threshold(bs, cs)}
        bt = entry["best_hindsight"]["threshold"]
        entry["best_hindsight"]["tpr_by_kind"] = {k: rate(r[name] > bt for r in bugs if r["kind"] == k) for k in kinds}
        if name == "cos_deficit":
            thr = 1.0 - 0.98
            entry["rule_of_thumb_0.98"] = {
                "tpr": rate(r[name] > thr for r in bugs), "far": rate(r[name] > thr for r in clean),
                "tpr_by_kind": {k: rate(r[name] > thr for r in bugs if r["kind"] == k) for k in kinds}}
        s["baselines"][name] = entry
    for name, flag, label in (("cos_cal", "cos_cal_flag", "global cosine threshold calibrated from known-good builds"),
                              ("rel_cal", "rel_cal_flag", "global relative-error-vs-last-known-good threshold calibrated from known-good builds")):
        s["baselines"][name] = {"description": label, "far": rate(r[flag] for r in clean),
                                "tpr": rate(r[flag] for r in bugs),
                                "tpr_by_kind": {k: rate(r[flag] for r in bugs if r["kind"] == k) for k in kinds}}
    return s


def write_summary_md(s, path):
    kinds = list(BUG_PLAN)
    L = []
    c = s["config"]
    L.append("# DriftScope evaluation summary\n")
    L.append(f"Model seeds: {c['model_seeds']}; calibration variants: {c['n_cal']}; bug builds per kind per model: {c['n_bug']}; "
             f"clean builds per model: {c['n_clean']}; k = {c['k']}, margin = {c['delta']}. "
             f"Totals: {s['n_bug_builds']} bug builds, {s['n_clean_builds']} clean builds.\n")
    L.append("Simulated device (INT8 weights, FP16 activations) running a 4-layer Llama-style transformer with seeded random weights "
             "and synthetic token sequences. Bugs are injected by construction. This tests the method, not a real chip.\n")
    L.append("## Injected bugs and their size\n")
    L.append("| bug | layer | median relative error vs last-known-good (final output) |\n|---|---|---|")
    for k in kinds:
        L.append(f"| {k} | {BUG_PLAN[k]} | {s['effect_size_vs_good'][k]:.1e} |")
    L.append("\n## Release-level detection (flagged at any of the sweep settings)\n")
    head = "| detector | false alarms on clean builds | " + " | ".join(kinds) + " | pooled TPR | TPR minus FAR |"
    L.append(head)
    L.append("|---|---|" + "---|" * (len(kinds) + 2))
    for comp, name in (("regression", "DriftScope gate vs last-known-good"), ("parity", "DriftScope gate vs float64 reference")):
        g = s["gate"][comp]
        L.append(f"| {name} | {g['far']:.1%} | " + " | ".join(f"{g['tpr'][k]:.0%}" for k in kinds)
                 + f" | {g['tpr_pooled']:.0%} | {g['J']:+.2f} |")
    b0 = s["baselines"]["cos_deficit"]
    r = b0["rule_of_thumb_0.98"]
    L.append(f"| Fixed: cosine < 0.98 vs reference | {r['far']:.1%} | " + " | ".join(f"{r['tpr_by_kind'][k]:.0%}" for k in kinds)
             + f" | {r['tpr']:.0%} | {r['tpr'] - r['far']:+.2f} |")
    for name, label in (("cos_cal", "Fixed global cosine threshold, calibrated from known-good builds (no hindsight)"),
                        ("rel_cal", "Fixed global error-vs-last-known-good threshold, calibrated from known-good builds (no hindsight)")):
        b = s["baselines"][name]
        L.append(f"| {label} | {b['far']:.1%} | " + " | ".join(f"{b['tpr_by_kind'][k]:.0%}" for k in kinds)
                 + f" | {b['tpr']:.0%} | {b['tpr'] - b['far']:+.2f} |")
    for name, label in (("cos_deficit", "Fixed: cosine vs reference, best threshold chosen with hindsight"),
                        ("rel_vs_good", "Fixed: relative error vs last-known-good, best threshold chosen with hindsight")):
        bh = s["baselines"][name]["best_hindsight"]
        L.append(f"| {label} | {bh['far']:.1%} | " + " | ".join(f"{bh['tpr_by_kind'][k]:.0%}" for k in kinds)
                 + f" | {bh['tpr']:.0%} | {bh['J']:+.2f} |")
    L.append("\nThe two hindsight baselines pick their threshold *after* seeing the answers, which favors the baselines. "
             "DriftScope's parameters, and the two 'calibrated from known-good builds' baselines, were fixed beforehand using clean builds only.\n")
    for comp, name in (("regression", "vs last-known-good"), ("parity", "vs float64 reference")):
        loc, ag = s["localization"][comp], s["agent"][comp]
        L.append(f"## Localization and root cause ({name}), among flagged bug builds\n")
        L.append("| bug | first layer over floor is exact | within 1 layer | onset position correct | agent finds cause | agent finds layer | mean experiments to find op |")
        L.append("|---|---|---|---|---|---|---|")

        def f(x):
            return "n/a" if x is None else f"{x:.0%}"
        for k in kinds:
            on = loc["onset_ok"].get(k)
            L.append(f"| {k} | {f(loc['layer_exact'][k])} | {f(loc['layer_within_1'][k])} | {f(on) if on is not None else '-'} | "
                     f"{f(ag['cause_correct'][k])} | {f(ag['layer_correct'][k])} | "
                     f"{'n/a' if ag['mean_stage1_runs'][k] is None else format(ag['mean_stage1_runs'][k], '.1f')} |")
        L.append(f"| pooled | {f(loc['layer_exact_pooled'])} | | | {f(ag['cause_correct_pooled'])} | {f(ag['layer_correct_pooled'])} | |\n")
    L.append("## Which settings flag each bug (DriftScope vs last-known-good), fraction of builds\n")
    labs = list(s["gate"]["regression"]["setting_flag_rates"][kinds[0]].keys())
    L.append("| bug | " + " | ".join(labs) + " |")
    L.append("|---|" + "---|" * len(labs))
    for k in kinds:
        rates = s["gate"]["regression"]["setting_flag_rates"][k]
        L.append(f"| {k} | " + " | ".join(f"{rates[lab]:.0%}" for lab in labs) + " |")
    L.append(f"\nSetting-level false-alarm rate on clean builds (vs last-known-good): {s['gate']['regression']['far_setting_level']:.2%}; "
             f"(vs reference): {s['gate']['parity']['far_setting_level']:.2%}.\n")
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(L))


def _json_default(o):
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    return str(o)


def write_outputs(out, records, cfg, log):
    summary = summarize(records, cfg)
    with open(os.path.join(out, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, default=_json_default)
    flat = [{k: v for k, v in r.items() if not k.endswith("_setting_flags")} for r in records]
    with open(os.path.join(out, "records.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(flat[0].keys()))
        w.writeheader()
        w.writerows(flat)
    write_summary_md(summary, os.path.join(out, "SUMMARY.md"))
    log(f"summary written to {out}/SUMMARY.md")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default="results")
    ap.add_argument("--model-seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--cal-variants", type=int, default=32)
    ap.add_argument("--bug-draws", type=int, default=5)
    ap.add_argument("--clean-draws", type=int, default=30)
    ap.add_argument("--k", type=float, default=5.0)
    ap.add_argument("--delta", type=float, default=0.10)
    ap.add_argument("--planner", choices=["rules", "anthropic"], default="rules")
    ap.add_argument("--model", default=None, help="Anthropic model name (only for --planner anthropic)")
    ap.add_argument("--save-records", default=None, help="save this run's records (JSON) so seeds can be run in separate steps")
    ap.add_argument("--merge", nargs="+", default=None, help="skip running; merge saved record files and write the summary")
    a = ap.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)

    def log(msg):
        print(msg, flush=True)

    if a.merge:
        records, seeds, runtime, cfg0 = [], [], 0, None
        for path in a.merge:
            with open(path, encoding="utf-8") as f:
                blob = json.load(f)
            records += blob["records"]
            seeds += blob["cfg"]["model_seeds"]
            runtime += blob["cfg"].get("runtime_seconds", 0)
            cfg0 = cfg0 or blob["cfg"]
        cfg = dict(cfg0, model_seeds=sorted(seeds), runtime_seconds=runtime)
        write_outputs(a.out, records, cfg, log)
        return

    t0 = time.time()
    records = []
    for ms in a.model_seeds:
        records += run_one_seed(ms, a.cal_variants, a.bug_draws, a.clean_draws, a.k, a.delta, a.planner, a.model, a.out, log)
    cfg = {"model_seeds": a.model_seeds, "n_cal": a.cal_variants, "n_bug": a.bug_draws, "n_clean": a.clean_draws,
           "k": a.k, "delta": a.delta, "planner": a.planner, "python": platform.python_version(),
           "numpy": np.__version__, "runtime_seconds": round(time.time() - t0)}
    if a.save_records:
        with open(a.save_records, "w", encoding="utf-8") as f:
            json.dump({"cfg": cfg, "records": records}, f, default=_json_default)
        log(f"records saved to {a.save_records}")
    else:
        write_outputs(a.out, records, cfg, log)
        log(f"done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
