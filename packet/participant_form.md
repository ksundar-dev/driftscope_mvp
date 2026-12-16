# Feedback request: reading numerical test reports (about 10 minutes)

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
