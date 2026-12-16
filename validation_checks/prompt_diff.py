"""Task 7: word-level diff of the Discussant (and Opponent) templates for the two conditions,
plus the rendered prompts for a real agent at iteration 1. Output: validation_checks/prompt_diff.md"""
import difflib
import json
import os
import re
from types import SimpleNamespace

import networkx as nx

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
F_BASE = "LLM_OD_model/sample_data/agents_instructions_theseus.json"
F_NEIGH = "LLM_OD_model/sample_data/agents_instructions_theseus_opinion_distr.json"
raw_b = open(os.path.join(ROOT, F_BASE), "rb").read()
raw_n = open(os.path.join(ROOT, F_NEIGH), "rb").read()
B = json.loads(raw_b)
N = json.loads(raw_n)
opmap = json.load(open(os.path.join(ROOT, "LLM_OD_model/sample_data/opinion_map.json")))

out = ["# Task 7 — prompt templates\n"]


def tokens(s):
    # keep newlines as visible tokens
    return re.findall(r"\n|[^\s]+", s)


def wdiff(a, b):
    ta, tb = tokens(a), tokens(b)
    sm = difflib.SequenceMatcher(a=ta, b=tb, autojunk=False)
    parts, changes = [], []
    show = lambda ts: " ".join("⏎" if t == "\n" else t for t in ts)
    for op, i1, i2, j1, j2 in sm.get_opcodes():
        if op == "equal":
            parts.append(show(ta[i1:i2]))
        else:
            if i2 > i1:
                parts.append("[-" + show(ta[i1:i2]) + "-]")
            if j2 > j1:
                parts.append("{+" + show(tb[j1:j2]) + "+}")
            changes.append((op, show(ta[i1:i2]), show(tb[j1:j2])))
    return " ".join(parts), changes


for role in ["discussant", "opponent"]:
    d, ch = wdiff(B[role], N[role])
    out.append(f"\n## {role}: word diff base → neighborhood\n\n`[-removed-]` `{{+added+}}`, ⏎ = newline\n\n```text\n{d}\n```\n")
    out.append(f"\n### {role}: list of every change ({len(ch)})\n\n| # | op | base | neighborhood |\n|---|---|---|---|\n")
    for i, (op, a, b) in enumerate(ch, 1):
        out.append(f"| {i} | {op} | `{a}` | `{b}` |\n")

# stray characters check
out.append("\n## Stray-character check on the parsed template strings\n\n| file | role | literal backslash-n | `}` count | `{` count | CR | placeholders |\n|---|---|---|---|---|---|---|\n")
for fname, T in [(F_BASE, B), (F_NEIGH, N)]:
    for role, s in T.items():
        out.append(f"| {fname} | {role} | {s.count(chr(92) + 'n')} | {s.count('}')} | {s.count('{')} | "
                   f"{s.count(chr(13))} | {', '.join(sorted(set(re.findall(r'{([^}]*)}', s))))} |\n")
out.append(f"\nRaw files use CRLF line endings outside the JSON strings: base={raw_b.count(b'\r\n')} CRLF, "
           f"neighborhood={raw_n.count(b'\r\n')} CRLF (irrelevant after json.load). `\\n` inside the JSON strings "
           "are JSON escapes and become real newlines in the prompt.\n")

# rendered example: real agent at iteration 1 (initial statuses), PAH-min0.1-h0.5, gemma agent file
agents = {a["name"]: a["status"] for a in json.load(open(os.path.join(
    ROOT, "LLM_OD_model/sample_data/agents_PAH-min0.1-h0.5_100_google_gemma-3-4b-it.json")))}
g = nx.read_edgelist(os.path.join(ROOT, "LLM_OD_model/data/min01/PAH-min0.1-h0.5.csv"), nodetype=str, delimiter=",")
disc = next(n for n in sorted(g.nodes, key=lambda x: int(x[1:])) if agents[n] == 0)
opp = next(n for n in g.neighbors(disc) if agents[n] == 6)
dist = {k: 0 for k in opmap.values()}
for n in g.neighbors(disc):
    dist[opmap[str(agents[n])]] += 1
deg = g.degree(disc)
opinion_distribution = "\n".join(f"{k}: {v / deg:.1%}" for k, v in dist.items())
ctx = dict(discussant_opinion=opmap[str(agents[disc])], opponent_opinion=opmap[str(agents[opp])],
           discussant=SimpleNamespace(name=disc), opponent=SimpleNamespace(name=opp),
           opinion_distribution=opinion_distribution)
out.append(f"\n## Rendered Discussant prompts (agent {disc}, opinion {agents[disc]} → "
           f"'{ctx['discussant_opinion']}', opponent {opp} '{ctx['opponent_opinion']}', PAH-min0.1-h0.5, iteration 1)\n")
for name, T in [("base", B), ("neighborhood", N)]:
    txt = T["discussant"].format(**ctx)
    first = txt.split(".")[0] + "."
    out.append(f"\n### {name}\n\nOpening sentence: `{first.strip()}`\n\n```text\n{txt}\n```\n")
out.append("\n## Opening sentence for every opinion value\n\n| value | map | base | neighborhood |\n|---|---|---|---|\n")
for k, v in opmap.items():
    c = dict(ctx, discussant_opinion=v)
    out.append(f"| {k} | {v} | `{B['discussant'].format(**c).split(' input.')[0]} input.` | "
               f"`{N['discussant'].format(**c).split(' input.')[0]} input.` |\n")
open(os.path.join(ROOT, "validation_checks", "prompt_diff.md"), "w").write("".join(out))
print("".join(out))
