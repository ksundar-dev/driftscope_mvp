# DriftScope evaluation summary

Model seeds: [0, 1, 2]; calibration variants: 32; bug builds per kind per model: 5; clean builds per model: 30; k = 5.0, margin = 0.1. Totals: 75 bug builds, 90 clean builds.

Simulated device (INT8 weights, FP16 activations) running a 4-layer Llama-style transformer with seeded random weights and synthetic token sequences. Bugs are injected by construction. This tests the method, not a real chip.

## Injected bugs and their size

| bug | layer | median relative error vs last-known-good (final output) |
|---|---|---|
| norm | 1 | 2.1e-03 |
| softmax | 2 | 5.2e-04 |
| kv_cache | 0 | 4.8e-03 |
| rope | 3 | 4.3e-02 |
| mask | 2 | 2.1e-01 |

## Release-level detection (flagged at any of the sweep settings)

| detector | false alarms on clean builds | norm | softmax | kv_cache | rope | mask | pooled TPR | TPR minus FAR |
|---|---|---|---|---|---|---|---|---|
| DriftScope gate vs last-known-good | 0.0% | 100% | 100% | 100% | 100% | 100% | 100% | +1.00 |
| DriftScope gate vs float64 reference | 0.0% | 0% | 0% | 100% | 100% | 100% | 60% | +0.60 |
| Fixed: cosine < 0.98 vs reference | 0.0% | 0% | 0% | 0% | 0% | 100% | 20% | +0.20 |
| Fixed global cosine threshold, calibrated from known-good builds (no hindsight) | 0.0% | 0% | 0% | 100% | 100% | 100% | 60% | +0.60 |
| Fixed global error-vs-last-known-good threshold, calibrated from known-good builds (no hindsight) | 0.0% | 100% | 100% | 100% | 100% | 100% | 100% | +1.00 |
| Fixed: cosine vs reference, best threshold chosen with hindsight | 0.0% | 33% | 0% | 100% | 100% | 100% | 67% | +0.67 |
| Fixed: relative error vs last-known-good, best threshold chosen with hindsight | 0.0% | 100% | 100% | 100% | 100% | 100% | 100% | +1.00 |

The two hindsight baselines pick their threshold *after* seeing the answers, which favors the baselines. DriftScope's parameters, and the two 'calibrated from known-good builds' baselines, were fixed beforehand using clean builds only.

## Localization and root cause (vs last-known-good), among flagged bug builds

| bug | first layer over floor is exact | within 1 layer | onset position correct | agent finds cause | agent finds layer | mean experiments to find op |
|---|---|---|---|---|---|---|
| norm | 100% | 100% | - | 100% | 100% | 1.0 |
| softmax | 100% | 100% | - | 100% | 100% | 1.0 |
| kv_cache | 100% | 100% | - | 100% | 100% | 2.0 |
| rope | 100% | 100% | 100% | 100% | 100% | 3.0 |
| mask | 100% | 100% | - | 100% | 100% | 1.3 |
| pooled | 100% | | | 100% | 100% | |

## Localization and root cause (vs float64 reference), among flagged bug builds

| bug | first layer over floor is exact | within 1 layer | onset position correct | agent finds cause | agent finds layer | mean experiments to find op |
|---|---|---|---|---|---|---|
| norm | n/a | n/a | - | n/a | n/a | n/a |
| softmax | n/a | n/a | - | n/a | n/a | n/a |
| kv_cache | 100% | 100% | - | 100% | 100% | 2.0 |
| rope | 100% | 100% | 100% | 100% | 100% | 3.0 |
| mask | 100% | 100% | - | 100% | 100% | 1.0 |
| pooled | 100% | | | 100% | 100% | |

## Which settings flag each bug (DriftScope vs last-known-good), fraction of builds

| bug | T=32, B=1 | T=32, B=4 | T=128, B=1 | T=128, B=4 | T=256, B=1 | T=256, B=4 | T=512, B=1 | T=512, B=4 |
|---|---|---|---|---|---|---|---|---|
| norm | 100% | 100% | 100% | 100% | 100% | 100% | 100% | 100% |
| softmax | 0% | 0% | 100% | 100% | 100% | 100% | 100% | 100% |
| kv_cache | 100% | 100% | 100% | 100% | 100% | 100% | 100% | 100% |
| rope | 0% | 0% | 0% | 0% | 100% | 100% | 100% | 100% |
| mask | 0% | 100% | 0% | 100% | 0% | 100% | 7% | 100% |

Setting-level false-alarm rate on clean builds (vs last-known-good): 0.00%; (vs reference): 0.00%.
