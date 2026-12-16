"""How do the Discussant's answers split between ACCEPT, REJECT, IGNORE,
two or more keywords, or none? (Reviewer comment R1.6)

Only debates between agents who disagree are counted, because only these
can change an opinion.

Usage: python validation_checks/answer_split.py
"""
import glob
import json
import re

import os
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FILES = glob.glob(f"{ROOT}/results/gemma_res_r1/*gemma-3-4b-it*.jsonl") + glob.glob(
    f"{ROOT}/results/llama_res_r1/*.jsonl"
)
KEYWORDS = re.compile(r"\b(accept|reject|ignore)\b", re.IGNORECASE)


def classify(answer):
    """Classify an answer by the distinct keywords it contains (whole words, any case)."""
    found = {k.lower() for k in KEYWORDS.findall(answer)}
    if len(found) == 0:
        return "none"
    if len(found) == 1:
        return found.pop() + " only"
    return "2+ keywords"


def code_label(answer):
    """The rule used by the simulation code (monitor_vllm.py): REJECT is checked first."""
    words = answer.lower().split()
    if "reject" in words:
        return "REJECT"
    if "accept" in words:
        return "ACCEPT"
    return "NONE"


counts = {}  # (model, condition) -> {category: count}

for path in FILES:
    model = "gemma" if "gemma" in path else "llama"
    condition = "neighborhood" if "theseus_opinion_distr_" in path else "base"
    table = counts.setdefault((model, condition), {})

    with open(path) as f:
        first_line = json.loads(f.readline())
        opinions_at_start = first_line["status"]  # opinions at the start of the iteration
        latest_opinions = opinions_at_start

        for i, line in enumerate(f):
            # A new iteration starts every 100 interactions. All debates of an
            # iteration were generated from the opinions at its start.
            if i % 100 == 0:
                opinions_at_start = latest_opinions

            record = json.loads(line)
            latest_opinions = record["status"]
            agents = record["interacting_agents"]
            discussant, opponent = agents["discussant"], agents["opponent"]

            if opinions_at_start[discussant] == opinions_at_start[opponent]:
                continue  # agents agree: no opinion can change

            answer = record["discussant_answer"] or ""
            category = classify(answer)
            table[category] = table.get(category, 0) + 1
            table["total"] = table.get("total", 0) + 1

            found = {k.lower() for k in KEYWORDS.findall(answer)}
            if {"accept", "reject"} <= found:
                table["ACCEPT and REJECT"] = table.get("ACCEPT and REJECT", 0) + 1
            if category == "2+ keywords":
                key = "2+ keywords, code says " + code_label(answer)
                table[key] = table.get(key, 0) + 1

for (model, condition), table in sorted(counts.items()):
    total = table["total"]
    print(f"\n{model} {condition}: {total:,} debates between agents who disagree")
    for category, n in sorted(table.items()):
        if category != "total":
            print(f"  {category:32s} {n:>9,}  {100 * n / total:6.2f}%")
