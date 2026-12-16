"""HTML reports (single self-contained file, inline SVG, no external resources)."""
import html
import math

import numpy as np

from .agent import COMP_TEXT
from .device import OP_DESCRIPTIONS
from .sweep import gate, localize

CSS = """
body{font-family:Arial,Helvetica,sans-serif;max-width:860px;margin:24px auto;padding:0 16px;color:#1b1b1b;line-height:1.45}
h1{font-size:22px;margin:0 0 4px} h2{font-size:16px;margin:26px 0 8px;border-bottom:1px solid #ddd;padding-bottom:4px}
.sub{color:#555;font-size:13px}
.verdict{padding:12px 16px;border-radius:6px;font-size:16px;margin:14px 0;font-weight:bold}
.fail{background:#fdecea;border:1px solid #e57373;color:#8a1c1c}.pass{background:#e8f5e9;border:1px solid #81c784;color:#1b5e20}
table{border-collapse:collapse;font-size:13px;margin:6px 0} th,td{border:1px solid #bbb;padding:5px 9px;text-align:center}
th{background:#eef2f7} td.l{text-align:left}
.ok{background:#e8f5e9}.warn{background:#fff3cd}.bad{background:#f8d7da}
.note{font-size:12px;color:#555}.box{background:#f6f7f9;border:1px solid #d5d9e0;border-radius:6px;padding:10px 14px;margin:10px 0}
svg text{font-family:Arial,Helvetica,sans-serif;font-size:11px;fill:#333}
"""


def e(x):
    return html.escape(str(x))


def fmt_ratio(x):
    if x >= 1000:
        return f"{x:,.0f}x"
    if x >= 100:
        return f"{x:.0f}x"
    if x >= 10:
        return f"{x:.1f}x"
    return f"{x:.2f}x"


def layer_labels(n_layers):
    return [f"L{i}" for i in range(n_layers)] + ["final"]


def _log_axis(values, floor_exp=None):
    vals = [v for v in values if v is not None and np.isfinite(v) and v > 0]
    lo = math.floor(math.log10(min(vals))) if vals else -6
    hi = math.ceil(math.log10(max(vals))) if vals else 0
    if hi == lo:
        hi += 1
    return lo, hi


def svg_layer_chart(labels, cand, upper, w=620, h=270):
    """Bars = noise-floor upper limit per layer; red dots = candidate's deviation."""
    ml, mr, mt, mb = 62, 12, 14, 46
    lo, hi = _log_axis(list(cand) + list(upper))
    pw, ph = w - ml - mr, h - mt - mb

    def y(v):
        v = max(v, 10.0 ** lo)
        return mt + ph * (1 - (math.log10(v) - lo) / (hi - lo))

    parts = [f'<svg viewBox="0 0 {w} {h}" width="{w}" height="{h}" role="img" aria-label="Deviation per layer versus noise floor">']
    for d in range(lo, hi + 1):
        yy = y(10.0 ** d)
        parts.append(f'<line x1="{ml}" y1="{yy:.1f}" x2="{w - mr}" y2="{yy:.1f}" stroke="#e3e3e3"/>')
        parts.append(f'<text x="{ml - 6}" y="{yy + 4:.1f}" text-anchor="end">1e{d}</text>')
    n = len(labels)
    slot = pw / n
    for i, lab in enumerate(labels):
        cx = ml + slot * (i + 0.5)
        top = y(upper[i])
        parts.append(f'<rect x="{cx - slot * 0.28:.1f}" y="{top:.1f}" width="{slot * 0.56:.1f}" height="{mt + ph - top:.1f}" fill="#cfd8dc"/>')
        parts.append(f'<circle cx="{cx:.1f}" cy="{y(cand[i]):.1f}" r="5.5" fill="#d32f2f"/>')
        parts.append(f'<text x="{cx:.1f}" y="{h - 28}" text-anchor="middle">{e(lab)}</text>')
    parts.append(f'<text x="{ml + pw / 2:.1f}" y="{h - 4}" text-anchor="middle">relative error (log scale); gray bar = noise-floor limit, red dot = candidate</text>')
    parts.append("</svg>")
    return "".join(parts)


def svg_position_chart(cand, upper, onset, w=620, h=240):
    """Per-token deviation vs the per-token floor limit, at one layer."""
    ml, mr, mt, mb = 62, 12, 14, 46
    n = len(cand)
    allv = [v for v in list(cand) + list(upper) if np.isfinite(v) and v > 0]
    lo, hi = _log_axis(allv)
    pw, ph = w - ml - mr, h - mt - mb

    def x(i):
        return ml + pw * (i / max(n - 1, 1))

    def y(v):
        v = max(v, 10.0 ** lo)
        return mt + ph * (1 - (math.log10(v) - lo) / (hi - lo))

    parts = [f'<svg viewBox="0 0 {w} {h}" width="{w}" height="{h}" role="img" aria-label="Deviation per token position">']
    for d in range(lo, hi + 1):
        yy = y(10.0 ** d)
        parts.append(f'<line x1="{ml}" y1="{yy:.1f}" x2="{w - mr}" y2="{yy:.1f}" stroke="#e3e3e3"/>')
        parts.append(f'<text x="{ml - 6}" y="{yy + 4:.1f}" text-anchor="end">1e{d}</text>')

    def polyline(series, color, width):
        seg, out = [], []
        for i, v in enumerate(series):
            if np.isfinite(v) and v > 0:
                seg.append(f"{x(i):.1f},{y(v):.1f}")
            elif seg:
                out.append(seg)
                seg = []
        if seg:
            out.append(seg)
        return "".join(f'<polyline fill="none" stroke="{color}" stroke-width="{width}" points="{" ".join(s)}"/>' for s in out)

    parts.append(polyline(upper, "#78909c", 1.5))
    parts.append(polyline(cand, "#d32f2f", 1.5))
    if onset is not None:
        parts.append(f'<line x1="{x(onset):.1f}" y1="{mt}" x2="{x(onset):.1f}" y2="{mt + ph}" stroke="#d32f2f" stroke-dasharray="4 3"/>')
        parts.append(f'<text x="{x(onset) + 4:.1f}" y="{mt + 11}">first position over limit: {onset}</text>')
    parts.append(f'<text x="{ml}" y="{h - 28}">0</text><text x="{w - mr}" y="{h - 28}" text-anchor="end">{n - 1}</text>')
    parts.append(f'<text x="{ml + pw / 2:.1f}" y="{h - 4}" text-anchor="middle">token position (gray = noise-floor limit, red = candidate)</text>')
    parts.append("</svg>")
    return "".join(parts)


def _heat_class(r):
    return "ok" if r <= 1 else ("warn" if r <= 3 else "bad")


def heatmap_table(engine, gate_out):
    ts = sorted({s.T for s in gate_out})
    bs = sorted({s.B for s in gate_out})
    by = {(s.T, s.B): v for s, v in gate_out.items()}
    rows = ['<table><tr><th>batch size \\ sequence length</th>' + "".join(f"<th>{t}</th>" for t in ts) + "</tr>"]
    for b in bs:
        cells = []
        for t in ts:
            v = by.get((t, b))
            if v is None:          # setting not part of this sweep
                cells.append("<td>-</td>")
            else:
                r = v["ratio_max"]
                cells.append(f'<td class="{_heat_class(r)}">{fmt_ratio(r)}</td>')
        rows.append(f"<tr><th>B={b}</th>{''.join(cells)}</tr>")
    rows.append("</table>")
    return "".join(rows)


def fixed_view_table(engine, evaluation, setting):
    labs = layer_labels(engine.n_layers)
    res = evaluation["parity"][setting]
    head = "".join(f"<th>{l}</th>" for l in labs)
    cos = "".join(f"<td>{c:.6f}</td>" for c in res["cos"])
    rel = "".join(f"<td>{r * 100:.3f}%</td>" for r in res["rel"])
    return (f"<table><tr><th></th>{head}</tr><tr><th>cosine vs reference</th>{cos}</tr>"
            f"<tr><th>relative error</th>{rel}</tr></table>")


def min_cosine(evaluation):
    return min(float(res["cos"].min()) for res in evaluation["parity"].values())


def build_report(title, engine, floors, evaluation, comp, agent, truth_note=None):
    """DriftScope report for one release candidate."""
    n_layers = engine.n_layers
    g = gate(floors, comp, evaluation[comp], n_layers)
    loc = localize(floors, comp, evaluation[comp], g, n_layers)
    n_flag = sum(v["flagged"] for v in g.values())
    labs = layer_labels(n_layers)
    out = [f"<!doctype html><html><head><meta charset='utf-8'><title>{e(title)}</title><style>{CSS}</style></head><body>"]
    out.append(f"<h1>{e(title)}</h1><div class='sub'>DriftScope conformance report. Compared against {e(COMP_TEXT[comp])}. "
               f"Noise floor measured from {floors.n_variants} harmless variations of the known-good build.</div>")
    if n_flag == 0:
        out.append("<div class='verdict pass'>PASS: the candidate stays inside the noise floor at every setting.</div>")
    else:
        worst = loc["setting"]
        out.append(f"<div class='verdict fail'>FAIL: the candidate leaves the noise floor at {n_flag} of {len(g)} settings "
                   f"(worst: {e(worst.label())}, {fmt_ratio(loc['ratio_max'])} the limit).</div>")
    out.append("<h2>1. Where does it fail?</h2><div class='note'>Each cell is the largest deviation at that setting divided by its noise-floor limit. "
               "Green means inside the limit.</div>")
    out.append(heatmap_table(engine, g))
    s = loc["setting"] if loc is not None else max(g, key=lambda k: g[k]["ratio_max"])
    res = evaluation[comp][s]
    vals = [g[s]["values"][f"rel_{i}"] for i in range(n_layers)] + [g[s]["values"]["rel_final"]]
    ups = [floors.keys[(comp, s)][f"rel_{i}"][2] for i in range(n_layers)] + [floors.keys[(comp, s)]["rel_final"][2]]
    if loc is not None:
        out.append(f"<h2>2. Where does it start?</h2><div class='note'>Worst setting: {e(s.label())}. "
                   f"The deviation first leaves the floor at <b>{e(labs[loc['first_layer']])}</b>.</div>")
    else:
        out.append(f"<h2>2. Closest to the limit</h2><div class='note'>Setting closest to its limit: {e(s.label())} "
                   f"({fmt_ratio(g[s]['ratio_max'])} the limit). Every layer is inside its noise floor.</div>")
    out.append(svg_layer_chart(labs, vals, ups))
    if loc is not None:
        arr = loc["first_layer"]
        cand_pos = res["rel_pos"][arr]
        up_pos = floors.pos[(comp, s)]["upper"][arr]
        out.append(f"<div class='note'>Per-token view at {e(labs[arr])}.</div>")
        out.append(svg_position_chart(cand_pos, up_pos, loc["onset_position"]))
        out.append("<h2>3. What is the likely cause?</h2>")
        if agent is not None:
            if agent.status == "confirmed":
                out.append(f"<div class='box'><b>Confirmed by experiment:</b> {e(OP_DESCRIPTIONS[agent.cause_op])}, "
                           f"layer {agent.cause_layer}.</div>")
            else:
                out.append("<div class='box'><b>Not identified.</b> No single-operation ablation restored conformance.</div>")
            out.append(f"<p>{e(agent.explanation)}</p><div class='note'>Explanation written by: {e(agent.explanation_source)}. "
                       f"Experiment planner: {e(agent.planner)}"
                       f"{' (fell back to rules ' + str(agent.n_fallbacks) + ' time(s))' if agent.n_fallbacks else ''}. "
                       "The conclusion comes from the experiments below, not from the language model.</div>")
            rows = ["<table><tr><th>stage</th><th>experiment (switched back to reference)</th><th>layers</th>"
                    "<th>deviation after (x limit)</th><th>back inside floor?</th></tr>"]
            for r in agent.records:
                rows.append(f"<tr><td>{r.stage}</td><td class='l'>{e(OP_DESCRIPTIONS[r.op])}</td>"
                            f"<td>{e(r.layers[0])}-{e(r.layers[-1])}</td><td>{fmt_ratio(r.ratio_after)}</td>"
                            f"<td class='{'ok' if r.restored else 'bad'}'>{'yes' if r.restored else 'no'}</td></tr>")
            rows.append("</table>")
            out.append("".join(rows))
    out.append("<h2>4. What a fixed threshold would have said</h2>")
    mc = min_cosine(evaluation)
    verdict = "no alarm (every layer above the 0.98 rule of thumb)" if mc >= 0.98 else "alarm"
    out.append(f"<div class='note'>Lowest cosine similarity to the reference at any layer and setting: {mc:.6f}. "
               f"Rule 'flag if cosine &lt; 0.98': <b>{e(verdict)}</b>. Values at the setting shown above:</div>")
    out.append(fixed_view_table(engine, evaluation, s))
    if truth_note:
        out.append(f"<h2>Answer key (hidden from participants)</h2><div class='box'>{e(truth_note)}</div>")
    out.append("<div class='note' style='margin-top:24px'>Simulated device: an INT8-weight / FP16-activation emulation of a small "
               "Llama-style transformer with injected bugs. This tests the method, not a real chip.</div></body></html>")
    return "".join(out)


def build_baseline_view(title, engine, evaluation):
    """What an engineer sees today: per-layer cosine / relative error vs the reference and vs the
    previous known-good build, with only the usual rule of thumb. No noise floors, no verdict."""
    out = [f"<!doctype html><html><head><meta charset='utf-8'><title>{e(title)}</title><style>{CSS}</style></head><body>"]
    out.append(f"<h1>{e(title)}</h1><div class='sub'>Layer-by-layer comparison of the release candidate against the float64 reference "
               "and against the previous known-good build.</div>")
    mc = min_cosine(evaluation)
    verdict = "no alarm" if mc >= 0.98 else "alarm"
    out.append(f"<div class='box'>Common rule of thumb: flag if cosine similarity &lt; 0.98 at any layer. Lowest value found: <b>{mc:.6f}</b> "
               f"&rarr; <b>{verdict}</b>.</div>")
    labs = layer_labels(engine.n_layers)
    head = "".join(f"<th>{l}</th>" for l in labs)
    for s in sorted(evaluation["parity"], key=lambda x: (x.B, x.T)):
        p, r = evaluation["parity"][s], evaluation["regression"][s]
        out.append(f"<h2>{e(s.label())}</h2><table><tr><th></th>{head}</tr>"
                   f"<tr><th>cosine vs reference</th>{''.join(f'<td>{c:.6f}</td>' for c in p['cos'])}</tr>"
                   f"<tr><th>relative error vs reference</th>{''.join(f'<td>{x * 100:.3f}%</td>' for x in p['rel'])}</tr>"
                   f"<tr><th>relative error vs previous known-good build</th>{''.join(f'<td>{x * 100:.4f}%</td>' for x in r['rel'])}</tr></table>")
    out.append("</body></html>")
    return "".join(out)
