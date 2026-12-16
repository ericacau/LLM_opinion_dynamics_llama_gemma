"""Pass 1: stream every log file once and write one row of derived features per interaction.

Raw texts are NOT copied; examples are fetched later by (file, line_no).
Output: validation_checks/data/interactions.parquet, validation_checks/data/file_checks.csv
Usage: python validation_checks/extract.py [--limit N]
"""
import json
import os
import re
import sys
from multiprocessing import Pool

import networkx as nx
import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
from common import (  # noqa: E402
    apply_rule, case_sensitive_label, code_label_discussant, code_label_opponent, echoed_opinion,
    keyword_category, keyword_set, negated_keywords, placeholder_kind, strict_label, ww_label,
)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DIRS = {"gemma": "results/gemma_res_r1", "llama": "results/llama_res_r1"}
OUT = os.path.join(ROOT, "validation_checks", "data")
NAME = re.compile(
    r"^theseus_(?P<cond>opinion_distr_)?theseus_same_(?P<llm>.+?)_(?P<run>\d+)_PAH-min(?P<min>[\d.]+)-h(?P<h>[\d.]+)\.jsonl$"
)


def load_graph(mn, h):
    folder = "min" + mn.replace(".", "")
    path = os.path.join(ROOT, "LLM_OD_model", "data", folder, f"PAH-min{mn}-h{h}.csv")
    g = nx.read_edgelist(path, nodetype=str, delimiter=",")
    return nx.relabel_nodes(g, lambda x: x.strip())


def load_agents(mn, h, llm):
    path = os.path.join(ROOT, "LLM_OD_model", "sample_data", f"agents_PAH-min{mn}-h{h}_100_{llm}.json")
    return {a["name"]: a["status"] for a in json.load(open(path))}


def process(args):
    model, fname = args
    m = NAME.match(fname)
    cond = "neighborhood" if m["cond"] else "base"
    mn, h, run, llm = m["min"], m["h"], int(m["run"]), m["llm"]
    g = load_graph(mn, h)
    agents0 = load_agents(mn, h, llm)
    path = os.path.join(ROOT, DIRS[model], fname)
    rows = []
    chk = dict(model=model, condition=cond, min=float(mn), h=float(h), run=run, file=fname,
               n_lines=0, n_interactions=0, n_non_edge_pairs=0, init_status_matches_agent_file=None,
               n_status_chain_breaks=0, iterations=set())
    prev_status = None
    cur_it, S0 = None, None  # S0 = statuses at the start of the current iteration
    for k in ("seq_ok_d", "seq_ok_o", "bat_ok_d", "bat_ok_o_elif", "bat_ok_o_if"):
        chk[k] = 0
    with open(path) as fh:
        for ln, line in enumerate(fh):
            chk["n_lines"] += 1
            d = json.loads(line)
            if "interacting_agents" not in d:
                chk["init_status_matches_agent_file"] = d["status"] == agents0
                prev_status = d["status"]
                continue
            chk["n_interactions"] += 1
            if d["iteration"] != cur_it:
                cur_it, S0 = d["iteration"], dict(prev_status)
            ia = d["interacting_agents"]
            ds, op = ia["discussant_opinion"], ia["opponent_opinion"]
            dn, on = ia["discussant"], ia["opponent"]
            ds0, op0 = S0[dn], S0[on]
            d_after, o_after = d["status"][dn], d["status"][on]
            if not g.has_edge(dn, on):
                chk["n_non_edge_pairs"] += 1
            if prev_status[dn] != ds or prev_status[on] != op:
                chk["n_status_chain_breaks"] += 1
            prev_status = d["status"]
            chk["iterations"].add(d["iteration"])
            dt, ot = d.get("discussant_answer"), d.get("opponent_answer")
            dk, okk = keyword_set(dt), keyword_set(ot)
            dc, oc = code_label_discussant(dt), code_label_opponent(ot)
            dsl, dss = strict_label(dt)
            osl, oss = strict_label(ot)
            # H1: sequential Monitor (rule applied to the logged pre-interaction opinions)
            seq = apply_rule(ds, op, dc, ot, "seq_if")
            # H2: batched MonitorVLLM (rule applied to start-of-iteration opinions, result overwrites)
            bat = apply_rule(ds0, op0, dc, ot, "vllm_elif")
            bat_if = apply_rule(ds0, op0, dc, ot, "seq_if")
            strict = apply_rule(ds0, op0, dsl, osl if osl in ("ACCEPT", "REJECT") else "NONE")
            seq_ok_d = seq[0] - ds == d["opinion_variation_discussant"]
            seq_ok_o = seq[1] - op == d["opinion_variation_opponent"]
            bat_ok_d = bat[0] == d_after
            bat_ok_o = bat[1] == o_after
            chk["seq_ok_d"] += seq_ok_d
            chk["seq_ok_o"] += seq_ok_o
            chk["bat_ok_d"] += bat_ok_d
            chk["bat_ok_o_elif"] += bat_ok_o
            chk["bat_ok_o_if"] += bat_if[1] == o_after
            okw = sorted(okk)
            rows.append(dict(
                model=model, condition=cond, min=float(mn), h=float(h), run=run,
                iteration=d["iteration"], file=fname, line_no=ln,
                ds=ds, op=op, ds0=ds0, op0=op0, d_after=d_after, o_after=o_after,
                dvar=d["opinion_variation_discussant"], ovar=d["opinion_variation_opponent"],
                d_echo=echoed_opinion(dt),
                d_len=len(dt or ""), o_len=len(ot or ""), o_is_none=ot is None,
                d_kw="+".join(dk), o_kw="+".join(okw),
                d_cat=keyword_category(dk), o_cat=keyword_category(okk),
                d_code=dc, o_code=oc, d_ww=ww_label(dk),
                o_ww=("ACCEPT" if "accept" in okk else ww_label(okk)),
                d_cs=case_sensitive_label(dt), o_cs=case_sensitive_label(ot),
                d_strict=dsl, d_strict_src=dss, o_strict=osl, o_strict_src=oss,
                d_placeholder=placeholder_kind(dt), o_placeholder=placeholder_kind(ot),
                d_neg="+".join(negated_keywords(dt)), o_neg="+".join(negated_keywords(ot)),
                seq_ok_d=seq_ok_d, seq_ok_o=seq_ok_o, bat_ok_d=bat_ok_d, bat_ok_o=bat_ok_o,
                rule_new_d=bat[0], rule_new_o=bat[1],
                strict_new_d=strict[0], strict_new_o=strict[1],
            ))
    chk["n_iterations"] = len(chk["iterations"])
    chk["min_iter"] = min(chk["iterations"]) if chk["iterations"] else None
    chk["max_iter"] = max(chk["iterations"]) if chk["iterations"] else None
    del chk["iterations"]
    return pd.DataFrame(rows), chk


def main():
    limit = int(sys.argv[sys.argv.index("--limit") + 1]) if "--limit" in sys.argv else None
    jobs = []
    for model, d in DIRS.items():
        for f in sorted(os.listdir(os.path.join(ROOT, d))):
            if NAME.match(f):
                jobs.append((model, f))
            elif f.endswith(".jsonl"):
                print("UNMATCHED FILE NAME:", d, f)
    if limit:
        jobs = jobs[:limit]
    print(f"{len(jobs)} files")
    os.makedirs(OUT, exist_ok=True)
    frames, checks = [], []
    cat_cols = ["model", "condition", "file", "d_kw", "o_kw", "d_cat", "o_cat", "d_code", "o_code",
                "d_ww", "o_ww", "d_cs", "o_cs", "d_strict", "d_strict_src", "o_strict", "o_strict_src",
                "d_placeholder", "o_placeholder", "d_neg", "o_neg"]
    with Pool(9) as pool:
        for i, (df, chk) in enumerate(pool.imap_unordered(process, jobs)):
            for c in cat_cols:
                df[c] = df[c].astype("category")
            frames.append(df)
            checks.append(chk)
            if (i + 1) % 25 == 0:
                print(f"  {i + 1}/{len(jobs)}", flush=True)
    for c in cat_cols:  # unify categories before concat
        cats = sorted(set().union(*[set(f[c].cat.categories) for f in frames]))
        for f in frames:
            f[c] = f[c].cat.set_categories(cats)
    df = pd.concat(frames, ignore_index=True)
    suffix = "_sample" if limit else ""
    df.to_parquet(os.path.join(OUT, f"interactions{suffix}.parquet"), index=False)
    pd.DataFrame(checks).sort_values(["model", "condition", "min", "h", "run"]).to_csv(
        os.path.join(OUT, f"file_checks{suffix}.csv"), index=False)
    print("rows:", len(df))


if __name__ == "__main__":
    main()
