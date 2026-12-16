# Success criteria (fix these BEFORE running anything on participants)

Date locked: ____________   Locked by: Kavin Sundar

## Part A: does the method work on planted bugs? (computed by `driftscope.experiment`)
Written after a few exploratory runs, but evaluated on random seeds that exploration never used.

| # | criterion | result in the submitted run |
|---|---|---|
| A1 | The gate (vs last-known-good) flags at least 4 of the 5 bug types in at least 80% of builds each | met: 5 of 5, 100% each |
| A2 | False alarms on clean builds are at most 5% | met: 0 of 90 (95% upper bound about 3%) |
| A3 | Net detection (true-positive rate minus false-alarm rate) beats the fixed rule "cosine < 0.98" | met: +1.00 vs +0.20 |
| A4 | Net detection beats a global threshold calibrated from known-good builds | **not met: tie (+1.00 vs +1.00)** |
| A5 | First layer over the floor is correct in at least 80% of flagged bug builds | met: 100% |
| A6 | The agent identifies the correct operation in at least 80% of flagged bug builds | met: 100% (with the caveat that it flips emulator flags) |
| A7 | The same gate compared with the float64 reference meets A1 | **not met: 3 of 5 bug types** |

## Part B: do outside engineers find the report useful? (computed by `driftscope.packet score`)
Edit `prereg.json` in the packet before contacting anyone, then do not change it. Defaults:
* B1: at least 60% of participants classify all 3 cases correctly with the DriftScope report
* B2: mean accuracy with the DriftScope report beats mean accuracy with today's view by at least 20 percentage points
* B3: at least 40% say "yes" to trying it on their own system
* B4: median clarity rating at least 4 out of 5
* Minimum participants: 3 (aim for 5)

How to read B1 and B2: the report states a verdict, so Part 2 accuracy mostly shows whether people *understand and
follow* it. The more informative answers are B3, B4, and what they say it would need to be trusted.
A failed criterion is a valid result; report it as it came out.
