"""Extra checks for reviewer comment R2.2.

(1) Chat-template leakage: count control tokens / role markers of Llama-2/Mistral, Llama-3 and Gemma
    formats in every generated text, plus output length stats (a mis-templated prompt typically
    produces leaked markers or run-on role continuations).
(2) Overwritten updates in the batched update loop (monitor_vllm.py:191-207): within one iteration an
    agent's final status is S0 + delta of the LAST debate that wrote it, so every earlier non-zero
    delta for that agent in the same iteration is lost. Broken down by node degree.

Outputs: validation_checks/out/template_markers.csv, out/length_stats.csv,
         out/overwrites_by_condition.csv, out/overwrites_by_degree.csv
"""
import json
import os
import re
import sys
from collections import defaultdict
from multiprocessing import Pool

import networkx as nx
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
from extract import DIRS, NAME, ROOT, load_graph  # noqa: E402

OUT = os.path.join(ROOT, "validation_checks", "out")
MARKERS = {
    "[INST]": re.compile(r"\[INST\]"), "[/INST]": re.compile(r"\[/INST\]"),
    "<<SYS>>": re.compile(r"<</?SYS>>"), "<s>/</s>": re.compile(r"</?s>"),
    "llama3 header/eot": re.compile(r"<\|(?:start_header_id|end_header_id|eot_id|begin_of_text)\|>"),
    "gemma turn": re.compile(r"<(?:start|end)_of_turn>"), "<bos>/<eos>": re.compile(r"<(?:bos|eos)>"),
    "role line (user/assistant/model)": re.compile(r"(?m)^\s*(?:user|assistant|model)\s*:?\s*$"),
}
FIELDS = ("opponent_statement", "discussant_answer", "opponent_answer")


def process(args):
    model, fname = args
    m = NAME.match(fname)
    cond = "neighborhood" if m["cond"] else "base"
    mn, h = m["min"], m["h"]
    g = load_graph(mn, h)
    deg = dict(g.degree())
    counts = defaultdict(int)
    lens = {f: [] for f in FIELDS}
    S0, cur_it, prev = None, None, None
    per_it = defaultdict(list)  # agent -> list of deltas (in write order) for current iteration
    deg_rows = defaultdict(lambda: [0, 0, 0])  # degree -> [writes, nonzero deltas, lost nonzero deltas]
    tot = dict(nonzero=0, lost=0, net_mismatch=0, agent_iters=0, nonzero_D=0, lost_D=0, nonzero_O=0, lost_O=0, realized_abs_move=0, intended_abs_move=0, agent_iters_moved_realized=0, agent_iters_moved_intended=0)

    def flush():
        for a, ds in per_it.items():
            d = deg[a]
            nz = [x for x, _ in ds if x != 0]
            lost = sum(1 for x, _ in ds[:-1] if x != 0)
            for x, r in ds[:-1]:
                if x != 0:
                    tot["lost_" + r] += 1
            for x, r in ds:
                if x != 0:
                    tot["nonzero_" + r] += 1
            deg_rows[d][0] += len(ds)
            deg_rows[d][1] += len(nz)
            deg_rows[d][2] += lost
            tot["nonzero"] += len(nz)
            tot["lost"] += lost
            tot["agent_iters"] += 1
            intended = min(6, max(0, S0[a] + sum(x for x, _ in ds)))
            if S0[a] + ds[-1][0] != intended:
                tot["net_mismatch"] += 1
            tot["realized_abs_move"] += abs(ds[-1][0])
            tot["intended_abs_move"] += abs(intended - S0[a])
            tot["agent_iters_moved_realized"] += ds[-1][0] != 0
            tot["agent_iters_moved_intended"] += intended != S0[a]
        per_it.clear()

    with open(os.path.join(ROOT, DIRS[model], fname)) as fh:
        for line in fh:
            d = json.loads(line)
            if "interacting_agents" not in d:
                prev = d["status"]
                continue
            if d["iteration"] != cur_it:
                if cur_it is not None:
                    flush()
                cur_it, S0 = d["iteration"], dict(prev)
            ia = d["interacting_agents"]
            dn, on = ia["discussant"], ia["opponent"]
            per_it[dn].append((d["status"][dn] - S0[dn], "D"))
            per_it[on].append((d["status"][on] - S0[on], "O"))
            prev = d["status"]
            for f in FIELDS:
                t = d.get(f) or ""
                lens[f].append(len(t))
                for k, rx in MARKERS.items():
                    if rx.search(t):
                        counts[(f, k)] += 1
    flush()
    return model, cond, counts, {f: np.array(v) for f, v in lens.items()}, dict(deg_rows), tot


def main():
    jobs = [(m, f) for m, d in DIRS.items() for f in sorted(os.listdir(os.path.join(ROOT, d))) if NAME.match(f)]
    agg_c = defaultdict(int)
    agg_l = defaultdict(list)
    agg_d = defaultdict(lambda: np.zeros(3, dtype=np.int64))
    agg_t = defaultdict(lambda: defaultdict(int))
    with Pool(9) as pool:
        for model, cond, c, l, dr, tot in pool.imap_unordered(process, jobs):
            for (f, k), v in c.items():
                agg_c[(model, cond, f, k)] += v
            for f, v in l.items():
                agg_l[(model, cond, f)].append(v)
            for dg, v in dr.items():
                agg_d[(model, cond, dg)] += np.array(v)
            for k, v in tot.items():
                agg_t[(model, cond)][k] += v
    rows = [dict(model=m, condition=c, field=f, marker=k, n_texts=v) for (m, c, f, k), v in agg_c.items()]
    mk = pd.DataFrame(rows, columns=["model", "condition", "field", "marker", "n_texts"])
    mk.to_csv(os.path.join(OUT, "template_markers.csv"), index=False)
    ls = []
    for (m, c, f), arrs in agg_l.items():
        a = np.concatenate(arrs)
        ls.append(dict(model=m, condition=c, field=f, n=len(a), empty=int((a == 0).sum()),
                       median_chars=float(np.median(a)), p99_chars=float(np.percentile(a, 99)),
                       max_chars=int(a.max()), n_over_6000_chars=int((a > 6000).sum())))
    pd.DataFrame(ls).sort_values(["model", "condition", "field"]).to_csv(
        os.path.join(OUT, "length_stats.csv"), index=False)
    t = pd.DataFrame([dict(model=m, condition=c, **v) for (m, c), v in agg_t.items()]).sort_values(["model", "condition"])
    t["pct_nonzero_changes_lost"] = 100 * t.lost / t.nonzero
    t["pct_discussant_changes_lost"] = 100 * t.lost_D / t.nonzero_D
    t["pct_opponent_changes_lost"] = 100 * t.lost_O / t.nonzero_O
    t["pct_agent_iterations_final_differs_from_additive"] = 100 * t.net_mismatch / t.agent_iters
    t.to_csv(os.path.join(OUT, "overwrites_by_condition.csv"), index=False)
    dd = pd.DataFrame([dict(model=m, condition=c, degree=dg, writes=v[0], nonzero=v[1], lost=v[2])
                       for (m, c, dg), v in agg_d.items()])
    dd.to_csv(os.path.join(OUT, "overwrites_by_degree.csv"), index=False)
    print(mk.pivot_table(index=["model", "condition"], columns="marker", values="n_texts", aggfunc="sum").fillna(0))
    print(pd.read_csv(os.path.join(OUT, "length_stats.csv")).to_string())
    print(t.to_string())


if __name__ == "__main__":
    main()
