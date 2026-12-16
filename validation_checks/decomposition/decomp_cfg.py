"""Decomposition by update rule (as in mech.py) for one configuration, straight from the logs.

Acc/Rej: Discussant ACCEPT/REJECT; Opp (= OA + OR): Opponent update after a Discussant REJECT;
Sup: updates overwritten within an iteration; Tot: logged change. Values are changes in mean opinion.
"""
import json, sys
import numpy as np
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # validation_checks/, for common.py
from common import apply_rule, code_label_discussant, code_label_opponent
def run_sums(path, max_lines=None):
    tot = dict(Acc=0, Rej=0, Opp=0, OA=0, OR=0, Sup=0, Tot=0); prev = None; cur = None; S0 = None; it_max = 0
    for ln, line in enumerate(open(path)):
        if max_lines and ln >= max_lines: break
        d = json.loads(line)
        if 'interacting_agents' not in d: prev = d['status']; continue
        if d['iteration'] != cur: cur, S0 = d['iteration'], dict(prev)
        it_max = max(it_max, d['iteration'])
        ia = d['interacting_agents']; dn, on = ia['discussant'], ia['opponent']
        ds, op = ia['discussant_opinion'], ia['opponent_opinion']; ds0, op0 = S0[dn], S0[on]
        dt, ot = d.get('discussant_answer'), d.get('opponent_answer')
        dc, oc = code_label_discussant(dt), code_label_opponent(ot)
        nd, no = apply_rule(ds0, op0, dc, ot, 'vllm_elif')
        tot['Acc'] += (nd - ds0) if dc == 'ACCEPT' else 0
        tot['Rej'] += (nd - ds0) if dc == 'REJECT' else 0
        tot['Opp'] += (no - op0) if dc == 'REJECT' and oc in ('ACCEPT', 'REJECT') else 0; tot['OA'] += (no - op0) if dc == 'REJECT' and oc == 'ACCEPT' else 0; tot['OR'] += (no - op0) if dc == 'REJECT' and oc == 'REJECT' else 0
        tot['Sup'] += (ds0 - ds) + (op0 - op)
        tot['Tot'] += d['opinion_variation_discussant'] + d['opinion_variation_opponent']
        prev = d['status']
    return {k: v / 100 for k, v in tot.items()}, it_max
if __name__ == '__main__':
    # usage: python decomp_cfg.py <run_0.jsonl> ... <run_9.jsonl>   (the 10 runs of one configuration)
    R = [run_sums(f)[0] for f in sys.argv[1:]]
    for f, r in zip(sys.argv[1:], R): print(os.path.basename(f), {k: round(v, 2) for k, v in r.items()})
    print('mean over runs:', {k: round(np.mean([r[k] for r in R]), 2) for k in R[0]})
