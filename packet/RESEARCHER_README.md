# Researcher notes (do NOT send this file or answer_key.json to participants)

1. Edit `prereg.json` (success criteria) and lock it before contacting anyone. Write the date here: ______
2. Send participants: the six `case*_view*.html` files and `participant_form.md`. Nothing else.
3. Each participant answers 6 classifications (3 cases x 2 views) plus the follow-up questions.
4. Fill `responses.csv` (columns: participant, case, view, answer) and `followup.csv`
   (participant, would_try, clarity, comments). Use anonymous IDs (P1, P2, ...), never names.
5. Score: `python -m driftscope.packet score --responses responses.csv --followup followup.csv --key answer_key.json --prereg prereg.json`

Known limitations to state in your report: participants always see Part 1 before Part 2 (a learning effect
can inflate Part 2 accuracy); the cases are simulated; the sample is small; Part 1 deliberately shows only
the comparison tables engineers use today, without a verdict.
