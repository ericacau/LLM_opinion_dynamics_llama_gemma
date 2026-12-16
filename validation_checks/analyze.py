"""Pass 2: tasks 3-6 from validation_checks/data/interactions.parquet.

Writes CSVs + markdown snippets into validation_checks/ (and validation_checks/out/).
All rule-level quantities use ds0/op0 = opinions at the START of the iteration, because the
batched monitors that produced the logs compute updates from those values (verified 100%).
"""
import json
import os
import random
from collections import defaultdict

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RC = os.path.join(ROOT, "validation_checks")
OUT = os.path.join(RC, "out")
os.makedirs(OUT, exist_ok=True)
DIRS = {"gemma": "results/gemma_res_r1", "llama": "results/llama_res_r1"}

df = pd.read_parquet(os.path.join(RC, "data", "interactions.parquet"))
for c in df.select_dtypes("category").columns:
    df[c] = df[c].astype(str)
df["parsed_opp"] = (df.d_code == "REJECT") & (df.ds0 != df.op0)  # opponent reaction actually used
MC = ["model", "condition"]
md = []  # markdown snippets for the report


def tbl(x, floatfmt=".2f", index=True):
    """Minimal markdown table writer (no tabulate dependency)."""
    x = x.copy()
    if isinstance(x, pd.Series):
        x = x.to_frame()
    if index:
        x = x.reset_index()
    x.columns = [" / ".join(map(str, c)) if isinstance(c, tuple) else str(c) for c in x.columns]

    def f(v):
        if isinstance(v, float):
            return format(v, floatfmt) if not v.is_integer() or floatfmt != ".0f" else str(int(v))
        return str(v)
    lines = ["| " + " | ".join(x.columns) + " |", "|" + "---|" * len(x.columns)]
    for _, r in x.iterrows():
        lines.append("| " + " | ".join(f(v) for v in r.values) + " |")
    return "\n".join(lines)


# ---------------------------------------------------------------- Task 3
CATS = ["ACCEPT_only", "REJECT_only", "IGNORE_only", "none"]
rows = []
for role, cat, code, ww, cs in [("discussant", "d_cat", "d_code", "d_ww", "d_cs"),
                                ("opponent", "o_cat", "o_code", "o_ww", "o_cs")]:
    subsets = {"all": df} if role == "discussant" else {"all": df, "parsed_after_REJECT": df[df.parsed_opp]}
    for sname, sub in subsets.items():
        for gname, keys in [("model_x_condition", MC), ("model_x_condition_x_h", MC + ["h"]),
                            ("model_x_condition_x_min", MC + ["min"])]:
            for k, g in sub.groupby(keys):
                n = len(g)
                code_vs_ww = (g[code] != g[ww])
                code_vs_cs = (g[code] != g[cs])
                for c, gc in g.groupby(cat):
                    rows.append(dict(role=role, subset=sname, grouping=gname,
                                     **dict(zip(keys, k)), category=c, count=len(gc), n_total=n,
                                     pct=100 * len(gc) / n,
                                     n_code_label_differs_from_wholeword=int((gc[code] != gc[ww]).sum()),
                                     n_code_label_differs_from_casesensitive=int((gc[code] != gc[cs]).sum())))
                rows.append(dict(role=role, subset=sname, grouping=gname, **dict(zip(keys, k)),
                                 category="__TOTAL__", count=n, n_total=n, pct=100.0,
                                 n_code_label_differs_from_wholeword=int(code_vs_ww.sum()),
                                 n_code_label_differs_from_casesensitive=int(code_vs_cs.sum())))
kd = pd.DataFrame(rows)
kd.to_csv(os.path.join(RC, "keyword_distribution.csv"), index=False)

for role, sname in [("discussant", "all"), ("opponent", "all"), ("opponent", "parsed_after_REJECT")]:
    s = kd[(kd.role == role) & (kd.subset == sname) & (kd.grouping == "model_x_condition")]
    s = s.assign(cat=s.category.where(s.category.isin(CATS + ["__TOTAL__"]), "multi (any)"))
    p = s[s.cat != "__TOTAL__"].pivot_table(index=MC, columns="cat", values="pct", aggfunc="sum").fillna(0)
    p = p[[c for c in CATS + ["multi (any)"] if c in p.columns]]
    tot = s[s.cat == "__TOTAL__"].set_index(MC)
    p["N"] = tot["count"]
    p["code≠wholeword (n)"] = tot["n_code_label_differs_from_wholeword"]
    p["code≠case-sens. (n)"] = tot["n_code_label_differs_from_casesensitive"]
    md.append(f"### T3 {role} ({sname}) — % of answers\n\n" + tbl(p) + "\n")
    print(md[-1])
    m = s[s.category.str.startswith("multi")].pivot_table(index=MC, columns="category", values="count",
                                                         aggfunc="sum").fillna(0).astype(int)
    md.append(f"### T3 {role} ({sname}) — multi-keyword combinations (counts)\n\n" + tbl(m) + "\n")
    print(md[-1])

# by h and min, discussant, compact: % REJECT_only / ACCEPT_only / multi / none
for dim in ["h", "min"]:
    s = kd[(kd.role == "discussant") & (kd.grouping == f"model_x_condition_x_{dim}")]
    s = s.assign(cat=s.category.where(s.category.isin(CATS + ["__TOTAL__"]), "multi"))
    p = s[s.cat != "__TOTAL__"].pivot_table(index=MC + [dim], columns="cat", values="pct",
                                            aggfunc="sum").fillna(0)
    md.append(f"### T3 discussant by {dim} — %\n\n" + tbl(p) + "\n")

# what drives code ≠ whole-word differences
for role, code, ww in [("discussant", "d_code", "d_ww"), ("opponent", "o_code", "o_ww")]:
    t = df[df[code] != df[ww]].groupby(MC + [ww, code]).size().rename("n").reset_index()
    md.append(f"### T3 {role}: code label vs whole-word label where they differ\n\n"
              + tbl(t, index=False) + "\n")

# ---------------------------------------------------------------- Task 4
def amb_stats(prefix):
    multi = df[df[f"{prefix}_cat"].str.startswith("multi")]
    g = multi.groupby(MC)
    r = pd.DataFrame({
        "n_multi": g.size(),
        "placeholder_exact": g[f"{prefix}_placeholder"].apply(lambda x: (x == "exact").sum()),
        "placeholder_variant": g[f"{prefix}_placeholder"].apply(lambda x: (x == "variant").sum()),
        "any_negation": g[f"{prefix}_neg"].apply(lambda x: (x != "").sum()),
        "neg_accept": g[f"{prefix}_neg"].apply(lambda x: x.str.contains("accept").sum()),
        "neg_reject": g[f"{prefix}_neg"].apply(lambda x: x.str.contains("reject").sum()),
        "neg_ignore": g[f"{prefix}_neg"].apply(lambda x: x.str.contains("ignore").sum()),
        "neither_placeholder_nor_negation": g.apply(
            lambda x: ((x[f"{prefix}_placeholder"] == "") & (x[f"{prefix}_neg"] == "")).sum()),
    })
    return r


for role, pre in [("discussant", "d"), ("opponent", "o")]:
    r = amb_stats(pre)
    r.to_csv(os.path.join(OUT, f"t4_ambiguous_{role}.csv"))
    md.append(f"### T4 {role}: multi-keyword answers\n\n" + tbl(r, ".0f") + "\n")
    print(md[-1])
    # also: placeholder/negation among ALL answers (not just multi)
    a = df.groupby(MC).agg(n=(f"{pre}_cat", "size"),
                           placeholder_any=(f"{pre}_placeholder", lambda x: (x != "").sum()),
                           negation_any=(f"{pre}_neg", lambda x: (x != "").sum()))
    md.append(f"### T4 {role}: placeholder / negation among all answers\n\n" + tbl(a, ".0f") + "\n")

# examples
rng = random.Random(42)
want = []  # (tag, row)
for model in ["gemma", "llama"]:
    for role, pre in [("discussant", "d"), ("opponent", "o")]:
        base = df if role == "discussant" else df[df.parsed_opp]
        for kind, mask in [("multi", base[f"{pre}_cat"].str.startswith("multi")),
                           ("none", base[f"{pre}_cat"] == "none")]:
            pool = base[mask & (base.model == model)]
            idx = rng.sample(list(pool.index), min(10, len(pool)))
            for i in idx:
                want.append((model, role, kind, i))
need = defaultdict(set)
for _, _, _, i in want:
    need[(df.at[i, "model"], df.at[i, "file"])].add(int(df.at[i, "line_no"]))
texts = {}
for (model, f), lines in need.items():
    with open(os.path.join(ROOT, DIRS[model], f)) as fh:
        for ln, line in enumerate(fh):
            if ln in lines:
                texts[(f, ln)] = json.loads(line)
ex = ["# Task 4 — random examples (seed 42)\n",
      "Label = what the original code assigned (`code`), the review's whole-word label (`ww`), and the strict "
      "slot label (`strict`). Opponent examples are drawn only from reactions the code actually parsed "
      "(Discussant labelled REJECT and opinions differed).\n"]
for model, role, kind, i in want:
    r = df.loc[i]
    d = texts[(r.file, int(r.line_no))]
    pre = role[0]
    txt = d["discussant_answer"] if role == "discussant" else d["opponent_answer"]
    ex.append(f"\n## {model} / {role} / {kind} — `{r.file}` line {int(r.line_no) + 1}\n\n"
              f"cond={r.condition}, min={r["min"]}, h={r.h}, run={r.run}, it={r.iteration}, "
              f"ds0={r.ds0}, op0={r.op0}, keywords={r[pre + '_kw'] or '-'}, code={r[pre + '_code']}, "
              f"ww={r[pre + '_ww']}, strict={r[pre + '_strict']} ({r[pre + '_strict_src']}), "
              f"placeholder={r[pre + '_placeholder'] or '-'}, negated={r[pre + '_neg'] or '-'}\n\n```text\n"
              + (txt or "<None>").strip() + "\n```\n")
open(os.path.join(RC, "examples_task4.md"), "w").write("".join(ex))

# ---------------------------------------------------------------- Task 5
for role, pre in [("discussant", "d"), ("opponent", "o")]:
    base = df if role == "discussant" else df[df.parsed_opp]
    t = base.groupby(MC).apply(lambda x: pd.Series({
        "N": len(x),
        "slot_found": (x[f"{pre}_strict_src"] == "slot").sum(),
        "fallback_last_kw": (x[f"{pre}_strict_src"] == "last_keyword").sum(),
        "no_keyword": (x[f"{pre}_strict_src"] == "none").sum(),
        "label_differs": (x[f"{pre}_code"] != x[f"{pre}_strict"]).sum(),
        "label_differs_excl_IGNORE": ((x[f"{pre}_code"] != x[f"{pre}_strict"])
                                      & (x[f"{pre}_strict"] != "IGNORE")).sum(),
    }))
    t["pct_differs"] = 100 * t.label_differs / t.N
    md.append(f"### T5 {role}: strict vs original labels\n\n" + tbl(t, ".2f") + "\n")
    print(md[-1])
    tr = base[base[f"{pre}_code"] != base[f"{pre}_strict"]]
    tr = tr.assign(transition=tr[f"{pre}_code"] + "→" + tr[f"{pre}_strict"]).groupby(MC + ["transition"]).size()
    tr = tr.unstack(fill_value=0)
    tr.to_csv(os.path.join(OUT, f"t5_transitions_{role}.csv"))
    md.append(f"### T5 {role}: transitions original→strict (counts)\n\n" + tbl(tr, ".0f") + "\n")
    print(md[-1])

cd = df.rule_new_d - df.ds0
sd = df.strict_new_d - df.ds0
co = df.rule_new_o - df.op0
so = df.strict_new_o - df.op0
flip = df.assign(d_flip=cd != sd, o_flip=co != so, any_flip=(cd != sd) | (co != so),
                 d_changed=cd != 0, o_changed=co != 0)
f = flip.groupby(MC).apply(lambda x: pd.Series({
    "N": len(x),
    "discussant_updates_orig": x.d_changed.sum(),
    "discussant_update_differs": x.d_flip.sum(),
    "  of which orig_change→no_change": (x.d_changed & (sd[x.index] == 0)).sum(),
    "  of which no_change→change": (~x.d_changed & (sd[x.index] != 0)).sum(),
    "  of which sign_reversed": (x.d_changed & (sd[x.index] != 0) & x.d_flip).sum(),
    "opponent_updates_orig": x.o_changed.sum(),
    "opponent_update_differs": x.o_flip.sum(),
    "any_update_differs": x.any_flip.sum(),
}))
f["pct_interactions_any_differs"] = 100 * f.any_update_differs / f.N
f.to_csv(os.path.join(OUT, "t5_update_flips.csv"))
md.append("### T5 one-step opinion-update flips (rule applied to logged start-of-iteration states)\n\n"
          + tbl(f, ".2f") + "\n")
print(md[-1])

# ---------------------------------------------------------------- Task 6
def cause(x):
    gt = x.op0 > x.ds0
    same = x.ds0 == x.op0
    clip = (x.d_code == "REJECT") & ((gt & (x.ds0 == 0)) | (~gt & (x.ds0 == 6))) & ~same
    none_lbl = (x.d_code == "NONE") & ~same
    ign = none_lbl & x.d_kw.str.contains("ignore")
    nokw = none_lbl & (x.d_cat == "none")
    out = pd.Series("e_other", index=x.index)
    out[nokw] = "d_no_keyword"
    out[ign] = "c_IGNORE"
    out[clip] = "b_REJECT_clipped_at_bound"
    out[same] = "a_same_opinion"
    return out


df["nochange"] = df.rule_new_d == df.ds0
nc = df[df.nochange].copy()
nc["cause"] = cause(nc)
# refine "other"
oth = nc.cause == "e_other"
nc.loc[oth & (nc.d_code == "NONE") & nc.d_kw.str.contains("accept|reject"), "cause"] = \
    "e_other: keyword present but not a bare token (e.g. 'REJECT.', '**ACCEPT**')"
t6 = nc.groupby(MC + ["cause"]).size().unstack(fill_value=0)
tot = df.groupby(MC).size()
t6pct = 100 * t6.div(nc.groupby(MC).size(), axis=0)
summary = pd.DataFrame({"N": tot, "no_change_n": df.groupby(MC).nochange.sum(),
                        "no_change_%": 100 * df.groupby(MC).nochange.mean(),
                        "logged_dvar==0_%": 100 * df.groupby(MC).dvar.apply(lambda s: (s == 0).mean())})
t6.to_csv(os.path.join(OUT, "t6_nochange_causes_counts.csv"))
md.append("### T6 no-change share (discussant, rule level)\n\n" + tbl(summary, ".2f") + "\n")
md.append("### T6 causes, % of no-change interactions\n\n" + tbl(t6pct, ".2f") + "\n")
md.append("### T6 causes, counts\n\n" + tbl(t6, ".0f") + "\n")
print(md[-3]); print(md[-2])

# by min for completeness
nc_min = 100 * nc.groupby(MC + ["min", "cause"]).size().unstack(fill_value=0).div(
    nc.groupby(MC + ["min"]).size(), axis=0)
nc_min.to_csv(os.path.join(OUT, "t6_nochange_causes_by_min_pct.csv"))

# supporting facts: label mix where opinions differ, where agents sit when they REJECT, flat runs
diff = df[df.ds0 != df.op0]
mix = 100 * pd.crosstab([diff.model, diff.condition], diff.d_code, normalize="index")
md.append("### T6 discussant label mix when ds0≠op0 (%)\n\n" + tbl(mix) + "\n")
rej = diff[diff.d_code == "REJECT"]
gt = rej.op0 > rej.ds0
rej_clip = ((gt & (rej.ds0 == 0)) | (~gt & (rej.ds0 == 6)))
rc = pd.DataFrame({"REJECT_n": rej.groupby(MC).size(),
                   "REJECT_clipped_%": 100 * rej_clip.groupby([rej.model, rej.condition]).mean()})
md.append("### T6 share of REJECTs (ds0≠op0) that were clipped at a bound\n\n" + tbl(rc) + "\n")
print(md[-2]); print(md[-1])
acc = diff[diff.d_code == "ACCEPT"].groupby(MC).size().rename("ACCEPT_n")
per_file = df.assign(ch=(df.rule_new_d != df.ds0) | (df.rule_new_o != df.op0),
                     logged=(df.dvar != 0) | (df.ovar != 0)).groupby(MC + ["file"]).agg(
    rule_changes=("ch", "sum"), logged_changes=("logged", "sum"))
flat = per_file.groupby(MC).agg(runs=("rule_changes", "size"),
                                runs_with_zero_rule_changes=("rule_changes", lambda s: (s == 0).sum()),
                                runs_with_zero_logged_changes=("logged_changes", lambda s: (s == 0).sum()),
                                median_rule_changes_per_run=("rule_changes", "median"))
flat = flat.join(acc)
md.append("### T6 runs with no opinion change at all\n\n" + tbl(flat, ".0f") + "\n")
print(md[-1])

# batched-state staleness (task 8 support)
st = df.groupby(MC).apply(lambda x: pd.Series({
    "N": len(x), "ds_logged≠ds0": (x.ds != x.ds0).sum(), "op_logged≠op0": (x.op != x.op0).sum(),
    "pct_ds_stale": 100 * (x.ds != x.ds0).mean()}))
md.append("### T8 stale states in batched iterations\n\n" + tbl(st, ".2f") + "\n")
gate = df.groupby(MC).apply(lambda x: pd.Series({
    "opp_changes_total": (x.rule_new_o != x.op0).sum(),
    "opp_changes_without_discussant_REJECT": ((x.rule_new_o != x.op0) & (x.d_code != "REJECT")).sum(),
    "opp_text_has_kw_but_not_parsed": ((~x.parsed_opp) & x.o_kw.str.contains("accept|reject")).sum(),
}))
md.append("### T8 opponent-reaction gating\n\n" + tbl(gate, ".0f") + "\n")
print(md[-2]); print(md[-1])

open(os.path.join(OUT, "tables.md"), "w").write("\n".join(md))
print("done")
