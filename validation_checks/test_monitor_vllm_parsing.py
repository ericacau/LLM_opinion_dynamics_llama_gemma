"""Run the REAL MonitorVLLM / MonitorOpinionDistributionVLLM debate code on hand-written answers.

The LLM call (generate_batch) is replaced by a stub that returns fixed texts, so everything else
-- prompt formatting, keyword parsing, opinion update, clipping, write-back -- is the unmodified
repository code. autogen/openai are not installed here; they are stubbed because the batched
monitors never call them. No repository file is modified.

Usage: python validation_checks/test_monitor_vllm_parsing.py
"""
import json
import os
import sys
import types

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "LLM_OD_model"))
for name, attrs in {"autogen": ["AssistantAgent", "ConversableAgent"], "openai": ["AsyncOpenAI"]}.items():
    mod = types.ModuleType(name)
    for a in attrs:
        setattr(mod, a, type(a, (), {}))
    sys.modules[name] = mod
from llm_network.classes import Agent, MonitorOpinionDistributionVLLM, MonitorVLLM  # noqa: E402

THEME = json.load(open(os.path.join(ROOT, "LLM_OD_model", "themes", "theseus_same.json")))
OPMAP = json.load(open(os.path.join(ROOT, "LLM_OD_model", "sample_data", "opinion_map.json")))
INSTR = {"base": json.load(open(os.path.join(ROOT, "LLM_OD_model", "sample_data", "agents_instructions_theseus.json"))),
         "neighborhood": json.load(open(os.path.join(ROOT, "LLM_OD_model", "sample_data",
                                                     "agents_instructions_theseus_opinion_distr.json")))}
LLM = "google/gemma-3-4b-it"


def make_monitor(cls, cond, ds, op, discussant_text, opponent_text):
    mon = cls({"config_list": None}, {LLM: {"model": LLM}}, agents_instruction=INSTR[cond], opinion_map=OPMAP,
              min_opinion=0, max_opinion=6, vllm_url=None, vllm_mode="offline")
    d, o, x = Agent("a1", ds, LLM), Agent("a2", op, LLM), Agent("a3", 6, LLM)
    d.add_neighbors([o, x]); o.add_neighbor(d); x.add_neighbor(d)
    mon.statuses = {"a1": ds, "a2": op, "a3": 6}
    calls = []

    def fake_generate(requests):  # round 1: opponent statement, 2: discussant, 3: opponent reaction
        calls.append(requests)
        out = {1: f"I {OPMAP[str(op)]} with the provided reasoning conclusion. I think that ...",
               2: discussant_text, 3: opponent_text}[len(calls)]
        return [out] * len(requests)
    mon.generate_batch = fake_generate
    return mon, d, o, calls


CASES = [
    # (description, discussant answer, opponent reaction)
    ("reviewer example", "I cannot ACCEPT your argument, I REJECT it.", "END"),
    ("both, ACCEPT is the decision", "I ACCEPT your stance, even if many would reject it.", "END"),
    ("negated accept, no REJECT", "I do not accept your argument.", "END"),
    ("plain ACCEPT", "My original opinion was ... my conclusion is: I ACCEPT your stance because ...", "END"),
    ("plain REJECT, opp REJECT", "... I REJECT your stance because ...", "I REJECT his stance."),
    ("plain REJECT, opp ACCEPT", "... I REJECT your stance because ...", "I ACCEPT his stance."),
    ("REJECT, opp 'I ACCEPT your REJECT stance'", "... I REJECT your stance because ...", "I ACCEPT your REJECT stance."),
    ("REJECT, opp 'I IGNORE your REJECT statement'", "... I REJECT your stance because ...", "I IGNORE your REJECT statement."),
    ("IGNORE", "... I IGNORE your stance because ...", "END"),
    ("template copied", "I <ACCEPT|REJECT|IGNORE> your stance because <argument>", "END"),
    ("keyword in brackets", "I <ACCEPT> your stance because ...", "END"),
    ("keyword with punctuation", "My conclusion: ACCEPT.", "END"),
    ("keyword in bold", "I **REJECT** your stance because ...", "END"),
    ("lower-case", "i reject your stance because ...", "END"),
    ("no keyword (Gemma style)", "... my conclusion is: I FULLY AGREE because ...", "END"),
]


def run(cls, cond, ds, op, dt, ot):
    mon, d, o, calls = make_monitor(cls, cond, ds, op, dt, ot)
    # iteration() draws random pairs; call debate_batch (which holds the parsing + update rule) directly
    res = mon.debate_batch([(d, o)], THEME)[0]
    return res[0] - ds, res[1] - op, calls


def main():
    rows = []
    for cls, cond in [(MonitorVLLM, "base"), (MonitorOpinionDistributionVLLM, "neighborhood")]:
        for desc, dt, ot in CASES:
            for ds, op in [(0, 6), (2, 5)]:
                dd, do, calls = run(cls, cond, ds, op, dt, ot)
                rows.append((cls.__name__, desc, ds, op, dd, do))
    w = max(len(r[1]) for r in rows)
    print(f"{'monitor':32} {'case':{w}}  ds op  Δdisc Δopp")
    for r in rows:
        print(f"{r[0]:32} {r[1]:{w}}  {r[2]:2} {r[3]:2}  {r[4]:+d}    {r[5]:+d}")
    # show the exact messages the real code builds for each round (base and neighborhood)
    for cls, cond in [(MonitorVLLM, "base"), (MonitorOpinionDistributionVLLM, "neighborhood")]:
        mon, d, o, calls = make_monitor(cls, cond, 0, 6, "I REJECT your stance.", "I REJECT his stance.")
        mon.debate_batch([(d, o)], "<THEME>")
        print(f"\n===== {cls.__name__}: messages sent to the model =====")
        for i, reqs in enumerate(calls, 1):
            print(f"--- round {i} ---")
            for m in reqs[0]["messages"]:
                print(f"[{m['role']}] {m['content']}")


if __name__ == "__main__":
    main()
