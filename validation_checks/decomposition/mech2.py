import os
import pandas as pd, numpy as np
HERE=os.path.dirname(os.path.abspath(__file__)); PARQUET=os.path.join(os.path.dirname(HERE),'data','interactions.parquet')   # written by ../extract.py
cols=['model','condition','min','h','run','iteration','ds','op','ds0','op0','dvar','ovar','d_code','o_code','rule_new_d','rule_new_o']
x=pd.read_parquet(PARQUET,columns=cols,filters=[('model','==','llama'),('condition','==','base'),('min','==',0.5)])
for c in ['d_code','o_code']: x[c]=x[c].astype(str)
d=x.rule_new_d-x.ds0; o=x.rule_new_o-x.op0
x['D_accept']=np.where(x.d_code=='ACCEPT',d,0); x['D_reject']=np.where(x.d_code=='REJECT',d,0)
x['O_react']=np.where(x.d_code=='REJECT',o,0); x['overwrite']=(x.ds0-x.ds)+(x.op0-x.op); x['realised']=x.dvar+x.ovar
M=['D_accept','D_reject','O_react','overwrite','realised']
for h in [0.0]:
    s=x[x.h==h]
    per=s.groupby('run')[M].sum()/100
    print('h',h,'per-run (change in mean opinion):'); print(per.round(2).to_string())
    print('mean',per.mean().round(2).to_dict(),'sd',per.std().round(2).to_dict())
    s=s.assign(phase=pd.cut(s.iteration,[0,5,20,100],labels=['1-5','6-20','21-100']))
    print((s.groupby(['phase'],observed=True)[M].sum()/1000).round(2).to_string())
# first iteration: raw acceptance asymmetry at the extremes, all h, llama base min0.5
f=x[x.iteration==1]
for (a,b) in [(0,6),(6,0)]:
    q=f[(f.ds0==a)&(f.op0==b)]
    print(f'iter1 ds0={a} op0={b}: n={len(q)} P(D ACCEPT)={ (q.d_code=="ACCEPT").mean():.3f}  P(D REJECT)={(q.d_code=="REJECT").mean():.3f}  P(O ACCEPT|D REJECT)={(q[q.d_code=="REJECT"].o_code=="ACCEPT").mean():.3f}')
