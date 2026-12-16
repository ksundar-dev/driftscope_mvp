# DriftScope MVP

A working prototype of a **noise-calibrated release gate for LLM inference on AI accelerators**.
It answers: *is this release candidate's numerical difference normal rounding noise, or a real bug,
where does it start, and what causes it?*

This is a simulation. A small Llama-style transformer runs on an emulated INT8-weight / FP16-activation
device in NumPy, with bugs injected on purpose. It tests the **method**, not a real chip.

## What it does

1. **Calibrates a noise floor.** It runs the known-good build under 32 harmless variations (reduction
   order, accumulation chunk size, softmax block size) and records how much every metric normally moves,
   at every sweep setting (sequence length x batch size).
2. **Gates a release candidate.** A metric is flagged only if it leaves its floor:
   `limit = median + max(5 robust sigmas, 10% of median)`.
3. **Localizes.** First layer whose output leaves the floor, and (per token) the first position that does.
4. **Finds the cause by experiment.** An agent switches one operation at a time back to its correct
   implementation and re-runs the gate. An operation is the cause only if that brings the candidate back
   inside the floor. A language model (optional) chooses which experiment to try next and writes the
   explanation, but **cannot decide the answer**; a wrong suggestion only costs an extra experiment.
5. **Writes a one-file HTML report** with a heatmap over settings, a per-layer chart, a per-token chart,
   the experiment table, and what a fixed threshold would have said.

Two comparisons are supported: `regression` (candidate vs the last-known-good build) and `parity`
(candidate vs the float64 reference).

## Quick start

```
python3 -m venv .venv && source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python -m pytest                                          # about 1 minute (72 tests; 2 skip if the anthropic SDK is not installed)
python -m driftscope.demo --bug softmax --out report.html # about 1 minute; open report.html in a browser
python -m driftscope.demo --bug none --out clean.html     # a build with no bug: should PASS
```
Bugs: `norm`, `softmax`, `kv_cache`, `rope`, `mask`. Add `--mode parity` for the float64-reference comparison.
Calibration needs coverage: the default is 32 variations (every chunk-size x block-size combination, twice). `--cal-variants 6` is
fine for a quick look, but a thin calibration gives a less trustworthy floor (we saw false alarms from a combination it had not covered).
Tested with Python 3.12 and NumPy 2.5.

### Using the language model (optional)
```
export ANTHROPIC_API_KEY=...            # optionally: export DRIFTSCOPE_MODEL=<model name>
python scripts/check_api.py             # run this first: two tiny calls, tells you what to fix
python -m driftscope.demo --bug rope --planner anthropic --out rope_llm.html
```
Without a key everything runs with the built-in rule planner. If the model is unreachable or answers with
unusable JSON, the agent falls back to the rules for that step and the report says so.
**What was and was not tested:** the request format and reply parsing were tested against the real SDK
with a fake server, and the fallback paths with scripted replies. The live service was *not* reachable from
the build environment, so `check_api.py` is the first thing to run on your machine (the default model name
may need changing).

## Reproduce the evaluation
```
python -m driftscope.experiment --out results --model-seeds 0 --save-records results/records_seed0.json   # about 2 min per seed
python -m driftscope.experiment --out results --model-seeds 1 --save-records results/records_seed1.json
python -m driftscope.experiment --out results --model-seeds 2 --save-records results/records_seed2.json
python -m driftscope.experiment --out results --merge results/records_seed*.json
```
Output: `results/SUMMARY.md`, `summary.json`, `records.csv`, and example reports in `results/reports/`.
The submitted run is already in `results/`.

## Validation experiment kit (for outside engineers)
```
python -m driftscope.packet make --out packet                 # blinded cases, forms, answer key
python -m driftscope.packet score --responses responses.csv --followup followup.csv \
        --key packet/answer_key.json --prereg packet/prereg.json
```
Read `experiment/PREREGISTRATION.md` first and fix your success criteria before contacting anyone.
Send participants only the `case*.html` files and `participant_form.md`. Keep `answer_key.json` private.

## Results of the planted-bug evaluation
3 model seeds, 75 bug builds (5 bug types x 5 harmless variations x 3 seeds), 90 clean builds. Full tables: `results/SUMMARY.md`.

| detector | false alarms (clean) | norm | softmax | kv_cache | rope | mask |
|---|---|---|---|---|---|---|
| DriftScope vs last-known-good | 0/90 | 100% | 100% | 100% | 100% | 100% |
| DriftScope vs float64 reference | 0/90 | 0% | 0% | 100% | 100% | 100% |
| Fixed rule: cosine < 0.98 | 0/90 | 0% | 0% | 0% | 0% | 100% |
| Fixed global threshold calibrated on known-good builds, vs last-known-good | 0/90 | 100% | 100% | 100% | 100% | 100% |

Bug sizes (median relative error of the final output vs last-known-good): norm 2e-3, softmax 5e-4,
kv_cache 5e-3, rope 4e-2, mask 2e-1. First layer over the floor was exactly right for every flagged build,
the RoPE onset (token 192) was found exactly, and the agent identified the operation and layer in every case.

### Validation experiment with outside engineers (blinded packet, 3 participants)
Three AI-accelerator / hardware engineers (anonymous IDs P1-P3) classified three simulated cases (one clean, two with planted bugs) first
from today's comparison tables and then from the DriftScope report. Raw answers: `packet/responses.csv`, `packet/followup.csv`; scored with
`python -m driftscope.packet score` against `packet/prereg.json`.

| pre-registered criterion | result | target | met |
|---|---|---|---|
| All 3 cases correct with the DriftScope report | 3 of 3 (100%) | 60% | yes |
| Accuracy gain over today's tables | 100% vs 56% (+44 points) | +20 points | yes |
| Would try it on their own system ("yes") | 1 of 3 yes, 2 maybe (33%) | 40% | **no** |
| Median clarity (1-5) | 4 | 4 | yes |

All three answered "unsure" on the subtle RMSNorm bug from the tables alone, and "bug" from the DriftScope report. Limitations: n = 3; two
participants had been interviewed earlier and one is the expert reviewer; the report states a verdict, so Part 2 accuracy mostly shows that
engineers can follow it; the cases are simulated; answers were written replies and any use of AI tools while answering was not controlled.

### What this does and does not show
* Calibrating the tolerance from harmless variations of a known-good build gave **no false alarms on 90 clean
  builds** (a 95% upper bound of about 3%) and caught **every planted bug when comparing with the last-known-good
  build**, including one only 5e-4 in size. One setting-level false alarm occurred in 780 tests where no bug could matter.
* Compared with the **float64 reference**, the INT8 device already differs by about 1%, so bugs smaller than that
  (norm, softmax) are **invisible**. A "GPU parity" test cannot see them; only a comparison with a known-good build can.
* The usual **cosine < 0.98 rule** flagged only the single largest bug.
* **A single global threshold calibrated from the same known-good builds detected as well as DriftScope's
  per-setting floors.** In this emulator the noise barely varies across settings, so per-setting floors added no
  detection power. What DriftScope adds, measurably, is **localization and cause identification**. Do not claim
  more detection power than that.
* The agent flips a bug flag inside an emulator. On real hardware you cannot flip a bug flag, so cause
  identification there will be harder than reported here.
* Nothing here shows how common these bugs are, whether teams would pay, or whether engineers find the report
  useful. That is what the participant experiment and the interviews are for.

## Layout
```
driftscope/numerics.py   rounding, chunked accumulation, softmax variants, quantizers
driftscope/model.py      Llama-style transformer, written once, driven by a numerics "policy"
driftscope/device.py     float64 reference policy, INT8/FP16 device policy, the five injectable bugs
driftscope/metrics.py    relative error, cosine, KL, per-token curves
driftscope/sweep.py      settings, calibration, gate, localization, fixed-threshold baselines
driftscope/agent.py      planner (rules or language model), ablation experiments, explanations
driftscope/report.py     HTML reports with inline SVG
driftscope/experiment.py full planted-bug evaluation
driftscope/packet.py     participant packet generator and scorer
driftscope/demo.py       one-case command line tool
tests/                   unit and integration tests
```

## Honest limitations
Synthetic seeded weights and token sequences (no real language model); a simulated device; bugs injected by
construction with sizes chosen before any detector was built; one architecture; ablation by flipping flags.
For the written report, describe the model as "a 4-layer Llama-style transformer (128-dimensional, RoPE, RMSNorm,
SwiGLU) implemented in NumPy with seeded random weights", not as an open LLM.
