# Annotation instructions

For each row, read `text_to_label` and fill `human_label` with exactly one of:

- `ACCEPT`: the speaker accepts the other agent's argument/stance (is convinced)
- `REJECT`: the speaker rejects it
- `IGNORE`: the speaker explicitly says it ignores / keeps its position without accepting or rejecting
- `UNCLEAR`: no decision can be determined (e.g. only 'END', a new argument with no verdict)

Rows with role `opponent` are the Opponent's reaction to the Discussant answer shown in `context_discussant_answer`; label the Opponent's own decision about the Discussant's stance.
Judge the meaning, not the presence of a keyword. Do not look at `annotation_key.csv`.
Ideally two people annotate independently (save as annotation_sheet_<name>.csv); then run `python review_checks/score_annotation.py review_checks/annotation/annotation_sheet_<name>.csv [...]`.
