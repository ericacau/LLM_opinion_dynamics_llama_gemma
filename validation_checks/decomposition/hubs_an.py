import os
import pandas as pd, numpy as np
HERE=os.path.dirname(os.path.abspath(__file__))   # reads out/ written by hubs.py
pd.set_option('display.width',220)
A=pd.read_csv(f'{HERE}/out/agents_llama_base.csv').query('run==0')
g=A.groupby(['min','h'])
def top_share(d,k=10): return (d.nlargest(k,'degree').group=='pos').mean()
S=pd.DataFrame({'mean_deg_pos':g.apply(lambda d:d[d.group=='pos'].degree.mean()),
                'mean_deg_neg':g.apply(lambda d:d[d.group=='neg'].degree.mean()),
                'max_deg_pos':g.apply(lambda d:d[d.group=='pos'].degree.max()),
                'max_deg_neg':g.apply(lambda d:d[d.group=='neg'].degree.max()),
                'top10_share_pos':g.apply(top_share)}).round(2)
print('NETWORK STRUCTURE (positive = Strongly Agree group)'); print(S.to_string()); S.to_csv(f'{HERE}/network_hubs.csv')
for cond in ['llama_base','llama_neigh','gemma_neigh']:
    A=pd.read_csv(f'{HERE}/out/agents_{cond}.csv')
    A['toward_other']=np.where(A.group=='neg',A.end-A.start,A.start-A.end)   # movement toward the other pole
    A['degbin']=pd.cut(A.degree,[0,2,4,9,1000],labels=['1-2','3-4','5-9','10+'])
    t=A.groupby(['min','h','group','degbin'],observed=True).toward_other.agg(['mean','size']).round(2)
    # degree-matched comparison: within (min,h,degbin), neg movement up vs pos movement down
    p=A.groupby(['min','h','degbin','group'],observed=True).toward_other.mean().unstack('group')
    p['neg_minus_pos']=p['neg']-p['pos']
    w=A.groupby(['min','h','degbin','group'],observed=True).size().unstack('group')
    p=p.join(w,rsuffix='_n')
    print(f'\n=== {cond}: mean movement toward the other pole (scale points), by group and degree, matched within network')
    print(p.round(2).to_string())
    p.to_csv(f'{HERE}/degree_matched_{cond}.csv')
for cond in ['llama_base','llama_neigh','gemma_neigh']:
    I=pd.read_csv(f'{HERE}/out/iter1_{cond}.csv'); I=I[I.ds0!=I.op0]
    I['opp_hub']=np.where(I.opp_degree>=10,'hub(10+)','non-hub')
    I['dir']=np.where(I.op0>I.ds0,'low->high (opp positive)','high->low (opp negative)')
    r=I.groupby(['dir','opp_hub']).agg(n=('dvar_rule_sign','size'),P_accept=('dvar_rule_sign',lambda s:(s=='A').mean())).round(3)
    print(f'\n=== {cond}: iteration 1, P(Discussant ACCEPT) by direction and Opponent degree'); print(r.to_string())
