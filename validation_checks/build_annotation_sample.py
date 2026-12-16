"""Blind manual-validation sample for the ACCEPT/REJECT/IGNORE parser (reviewer R2.2).

Per model x condition:
  40 random Discussant answers            (stratum "random_D": unbiased accuracy estimate)
  20 random parsed Opponent reactions     (stratum "random_O": after a Discussant REJECT, ds0 != op0)
  15 "hard" Discussant answers            (stratum "hard_D": multi-keyword, no keyword, or code label !=
                                           whole-word label; reported separately, never pooled)
= 300 items. Items are shuffled; the annotation sheet shows only text (and, for Opponent reactions,
the Discussant answer they respond to). Model, condition and parser labels are in a separate key file.

Outputs: validation_checks/annotation/annotation_sheet.csv  (give this to annotators)
         validation_checks/annotation/annotation_key.csv    (keep hidden until scoring)
"""
import json
import os
from collections import defaultdict

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DIRS = {"gemma": "results/gemma_res_r1", "llama": "results/llama_res_r1"}
OUT = os.path.join(ROOT, "validation_checks", "annotation")
os.makedirs(OUT, exist_ok=True)
SEED = 2026

df = pd.read_parquet(os.path.join(ROOT, "validation_checks", "data", "interactions.parquet"),
                     columns=["model", "condition", "min", "h", "run", "iteration", "file", "line_no", "ds0", "op0",
                              "d_cat", "o_cat", "d_code", "o_code", "d_ww", "d_strict", "o_strict"])
for c in df.select_dtypes("category").columns:
    df[c] = df[c].astype(str)
parsed_o = (df.d_code == "REJECT") & (df.ds0 != df.op0)
hard = df.d_cat.str.startswith("multi") | (df.d_cat == "none") | (df.d_code != df.d_ww)

picks = []
for (m, c), g in df.groupby(["model", "condition"]):
    picks.append(g.sample(40, random_state=SEED).assign(stratum="random_D", role="discussant"))
    picks.append(g[parsed_o.loc[g.index]].sample(20, random_state=SEED).assign(stratum="random_O", role="opponent"))
    gh = g[hard.loc[g.index]]
    picks.append(gh.sample(min(15, len(gh)), random_state=SEED).assign(stratum="hard_D", role="discussant"))
s = pd.concat(picks).sample(frac=1, random_state=SEED).reset_index(drop=True)
s["item_id"] = [f"item{i:03d}" for i in range(1, len(s) + 1)]

need = defaultdict(set)
for _, r in s.iterrows():
    need[(r.model, r.file)].add(int(r.line_no))
rec = {}
for (m, f), lines in need.items():
    with open(os.path.join(ROOT, DIRS[m], f)) as fh:
        for ln, line in enumerate(fh):
            if ln in lines:
                rec[(f, ln)] = json.loads(line)
sheet, key = [], []
for _, r in s.iterrows():
    d = rec[(r.file, int(r.line_no))]
    if r.role == "discussant":
        text, ctx = d["discussant_answer"], ""
        code, strict = r.d_code, r.d_strict
    else:
        text, ctx = d["opponent_answer"], d["discussant_answer"]
        code, strict = r.o_code, r.o_strict
    sheet.append(dict(item_id=r.item_id, role=r.role, context_discussant_answer=ctx, text_to_label=text,
                      human_label="", notes=""))
    key.append(dict(item_id=r.item_id, model=r.model, condition=r.condition, stratum=r.stratum, role=r.role,
                    code_label=code, strict_label=strict, file=r.file, line=int(r.line_no) + 1))
pd.DataFrame(sheet).to_csv(os.path.join(OUT, "annotation_sheet.csv"), index=False)
pd.DataFrame(key).to_csv(os.path.join(OUT, "annotation_key.csv"), index=False)
open(os.path.join(OUT, "INSTRUCTIONS.md"), "w").write(
    "# Annotation instructions\n\n"
    "For each row, read `text_to_label` and fill `human_label` with exactly one of:\n\n"
    "- `ACCEPT`: the speaker accepts the other agent's argument/stance (is convinced)\n"
    "- `REJECT`: the speaker rejects it\n"
    "- `IGNORE`: the speaker explicitly says it ignores / keeps its position without accepting or rejecting\n"
    "- `UNCLEAR`: no decision can be determined (e.g. only 'END', a new argument with no verdict)\n\n"
    "Rows with role `opponent` are the Opponent's reaction to the Discussant answer shown in "
    "`context_discussant_answer`; label the Opponent's own decision about the Discussant's stance.\n"
    "Judge the meaning, not the presence of a keyword. Do not look at `annotation_key.csv`.\n"
    "Ideally two people annotate independently (save as annotation_sheet_<name>.csv); then run "
    "`python validation_checks/score_annotation.py validation_checks/annotation/annotation_sheet_<name>.csv [...]`.\n")
print(s.groupby(["model", "condition", "stratum"]).size().unstack())
