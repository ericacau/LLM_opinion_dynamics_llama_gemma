"""How agents are paired: checks on all logs.

Code (monitor_vllm.py:173-183, agent.py:97-103, 169-181): each iteration shuffles the agents; every agent
is Discussant exactly once; its Opponent is a uniformly random neighbor (np.random.choice), drawn
independently for each Discussant. Hence the expected number of times agent i is Opponent per iteration
is sum_{j in N(i)} 1/deg(j).

Outputs: validation_checks/out/interaction_checks.csv, out/opponent_load_by_degree.csv
"""
import json
import os
import sys
from collections import Counter, defaultdict
from multiprocessing import Pool

import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
from extract import DIRS, NAME, ROOT, load_graph  # noqa: E402

OUT = os.path.join(ROOT, "validation_checks", "out")


def process(args):
    model, fname = args
    m = NAME.match(fname)
    cond = "neighborhood" if m["cond"] else "base"
    g = load_graph(m["min"], m["h"])
    deg = dict(g.degree())
    expected = {i: sum(1 / deg[j] for j in g.neighbors(i)) for i in g}
    res = dict(model=model, condition=cond, file=fname, iterations=0, iters_all_discussant_once=0,
               self_pairs=0, non_neighbor_pairs=0, same_pair_both_directions=0)
    opp_count = Counter()
    by_it = defaultdict(list)
    with open(os.path.join(ROOT, DIRS[model], fname)) as fh:
        for line in fh:
            d = json.loads(line)
            if "interacting_agents" in d:
                ia = d["interacting_agents"]
                by_it[d["iteration"]].append((ia["discussant"], ia["opponent"]))
    for it, pairs in by_it.items():
        res["iterations"] += 1
        ds = [a for a, _ in pairs]
        res["iters_all_discussant_once"] += (len(ds) == 100 and len(set(ds)) == 100)
        res["self_pairs"] += sum(a == b for a, b in pairs)
        res["non_neighbor_pairs"] += sum(not g.has_edge(a, b) for a, b in pairs)
        ps = set(pairs)
        res["same_pair_both_directions"] += sum((b, a) in ps for a, b in pairs) // 2
        opp_count.update(b for _, b in pairs)
    n_it = res["iterations"]
    load = [dict(model=model, condition=cond, degree=deg[i], expected_per_iter=expected[i],
                 observed_per_iter=opp_count[i] / n_it) for i in g]
    return res, load


def main():
    jobs = [(m, f) for m, d in DIRS.items() for f in sorted(os.listdir(os.path.join(ROOT, d))) if NAME.match(f)]
    rows, loads = [], []
    with Pool(9) as pool:
        for r, l in pool.imap_unordered(process, jobs):
            rows.append(r)
            loads += l
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUT, "interaction_checks.csv"), index=False)
    print(df.groupby(["model", "condition"])[["iterations", "iters_all_discussant_once", "self_pairs",
                                               "non_neighbor_pairs", "same_pair_both_directions"]].sum())
    ld = pd.DataFrame(loads)
    ld["deg_bin"] = pd.cut(ld.degree, [0, 5, 10, 20, 40, 1000], labels=["1-5", "6-10", "11-20", "21-40", ">40"])
    t = ld.groupby("deg_bin", observed=True).agg(agents=("degree", "size"), expected=("expected_per_iter", "mean"),
                                                 observed=("observed_per_iter", "mean"))
    t.to_csv(os.path.join(OUT, "opponent_load_by_degree.csv"))
    print(t.round(2))
    print("corr(expected, observed) =", round(ld.expected_per_iter.corr(ld.observed_per_iter), 4))


if __name__ == "__main__":
    main()
