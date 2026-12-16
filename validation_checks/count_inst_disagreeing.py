"""Count Gemma Discussant answers containing [/INST] in debates between disagreeing agents."""
import json, glob, collections, sys
import os
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)   # validation_checks/ and repository root
cnt=collections.Counter(); tot=collections.Counter()
for f in glob.glob(f'{ROOT}/results/gemma_res_r1/*gemma-3-4b-it*.jsonl'):
    cond='neighborhood' if 'opinion_distr' in f else 'base'
    with open(f) as fh:
        for line in fh:
            if '[/INST]' not in line and '[INST]' not in line: continue
            d=json.loads(line)
            ia=d.get('interacting_agents')
            if not ia or ia['discussant_opinion']==ia['opponent_opinion']: continue
            t=d.get('discussant_answer') or ''
            if '[/INST]' in t or '[INST]' in t: cnt[cond]+=1
print(dict(cnt))
