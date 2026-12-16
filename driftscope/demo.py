"""Run DriftScope on one release candidate and write an HTML report.

Examples:
  python -m driftscope.demo --bug softmax --mode regression --out report.html
  python -m driftscope.demo --bug none --out clean.html
  ANTHROPIC_API_KEY=... python -m driftscope.demo --bug rope --planner anthropic --out rope.html
"""
import argparse

from .agent import make_planner, run_agent
from .device import OPS, Bug, DeviceConfig
from .experiment import BUG_PLAN
from .model import ModelConfig
from .report import build_report, fmt_ratio
from .sweep import Engine, calibrate, gate, localize, make_variants


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bug", choices=["none"] + list(OPS), default="softmax")
    ap.add_argument("--layer", type=int, default=None, help="layer to inject the bug into (default: the experiment's choice)")
    ap.add_argument("--mode", choices=["parity", "regression"], default="regression")
    ap.add_argument("--planner", choices=["rules", "anthropic"], default="rules")
    ap.add_argument("--model", default=None, help="Anthropic model name (default: env DRIFTSCOPE_MODEL or claude-sonnet-5-5)")
    ap.add_argument("--model-seed", type=int, default=0)
    ap.add_argument("--cal-variants", type=int, default=32)
    ap.add_argument("--variant-seed", type=int, default=777, help="which harmless variation the candidate build uses")
    ap.add_argument("--out", default="report.html")
    a = ap.parse_args(argv)

    eng = Engine(ModelConfig(seed=a.model_seed))
    print(f"Calibrating the noise floor from {a.cal_variants} harmless variations of the known-good build ...", flush=True)
    floors, _ = calibrate(eng, make_variants(a.cal_variants, 1))

    layer = BUG_PLAN.get(a.bug) if a.layer is None else a.layer
    bugs = () if a.bug == "none" else (Bug(a.bug, layer),)
    cfg = DeviceConfig(make_variants(1, a.variant_seed)[0], bugs)
    print(f"Testing candidate: {'no injected bug' if not bugs else f'{a.bug} bug in layer {layer}'}", flush=True)
    ev = eng.evaluate(cfg)
    g = gate(floors, a.mode, ev[a.mode], eng.n_layers)
    loc = localize(floors, a.mode, ev[a.mode], g, eng.n_layers)

    try:
        planner, explain = make_planner(a.planner, a.model)
    except (RuntimeError, ImportError) as exc:
        raise SystemExit(f"Cannot use --planner {a.planner}: {exc}\n"
                         "Set ANTHROPIC_API_KEY and run `pip install anthropic`, or use --planner rules (offline).")
    agent = run_agent(eng, floors, a.mode, cfg, g, loc, planner, explain)
    html = build_report(f"DriftScope report: {'clean build' if not bugs else a.bug + ' bug'}", eng, floors, ev, a.mode, agent,
                        truth_note=None)
    with open(a.out, "w", encoding="utf-8") as f:
        f.write(html)

    n_flag = sum(v["flagged"] for v in g.values())
    if loc is None:
        print(f"PASS: inside the noise floor at all {len(g)} settings.")
    else:
        print(f"FAIL: outside the noise floor at {n_flag} of {len(g)} settings; worst {loc['setting'].label()} "
              f"({fmt_ratio(loc['ratio_max'])} the limit); first layer over the floor: L{loc['first_layer']}.")
        print(f"Root cause ({agent.status}): {agent.cause_op} in layer {agent.cause_layer}; "
              f"planner {agent.planner}; stage-1 experiments {agent.n_stage1}.")
        if agent.llm_errors:
            print("Language-model notes:", *agent.llm_errors, sep="\n  - ")
    print(f"Report written to {a.out}")


if __name__ == "__main__":
    main()
