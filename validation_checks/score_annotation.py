"""Score filled annotation sheets against the parser labels.

Usage: python validation_checks/score_annotation.py SHEET1.csv [SHEET2.csv]
With two sheets: inter-annotator agreement (Cohen's kappa), then the parser is scored against items
where annotators agree. Code label NONE is compared with human IGNORE/UNCLEAR as "no change"
(that is how the simulation treats it); exact-label agreement is reported too.
"""
import os
import sys

import pandas as pd

KEY = os.path.join(os.path.dirname(os.path.abspath(__file__)), "annotation", "annotation_key.csv")


def kappa(a, b):
    a, b = pd.Series(a).reset_index(drop=True), pd.Series(b).reset_index(drop=True)
    po = (a == b).mean()
    cats = set(a) | set(b)
    pe = sum((a == c).mean() * (b == c).mean() for c in cats)
    return (po - pe) / (1 - pe) if pe < 1 else 1.0


def effect(lbl):
    return {"ACCEPT": "toward", "REJECT": "away"}.get(lbl, "no_change")


sheets = [pd.read_csv(p).set_index("item_id") for p in sys.argv[1:]]
for s in sheets:
    s["human_label"] = s["human_label"].astype(str).str.strip().str.upper()
key = pd.read_csv(KEY).set_index("item_id")
h = sheets[0]["human_label"]
if len(sheets) == 2:
    h2 = sheets[1]["human_label"]
    print(f"Inter-annotator: agreement={(h == h2).mean():.3f}, Cohen kappa={kappa(h, h2):.3f}")
    h = h[h == h2]
    print(f"Scoring on {len(h)} items with annotator agreement")
k = key.join(h.rename("human"), how="inner")
k = k[k.human.isin(["ACCEPT", "REJECT", "IGNORE", "UNCLEAR"])]
k["effect_ok"] = k.code_label.map(effect) == k.human.map(effect)
k["exact_ok"] = k.code_label == k.human
k["strict_effect_ok"] = k.strict_label.map(effect) == k.human.map(effect)
res = k.groupby(["stratum", "model", "condition"]).agg(
    n=("human", "size"), code_effect_acc=("effect_ok", "mean"), code_exact_acc=("exact_ok", "mean"),
    strict_effect_acc=("strict_effect_ok", "mean"))
print(res.round(3).to_string())
for st in ["random_D", "random_O"]:
    x = k[k.stratum == st]
    if len(x):
        print(f"\n{st}: code-vs-human confusion (rows=code, cols=human)")
        print(pd.crosstab(x.code_label, x.human).to_string())
        print(f"Cohen kappa (effect level) = {kappa(x.code_label.map(effect), x.human.map(effect)):.3f}")
