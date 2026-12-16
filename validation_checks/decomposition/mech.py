import os
import pandas as pd, numpy as np
HERE=os.path.dirname(os.path.abspath(__file__)); PARQUET=os.path.join(os.path.dirname(HERE),'data','interactions.parquet')   # written by ../extract.py
cols=['model','condition','min','h','run','ds','op','ds0','op0','dvar','ovar','d_code','o_code','rule_new_d','rule_new_o']
x=pd.read_parquet(PARQUET,columns=cols)
for c in ['model','condition','d_code','o_code']: x[c]=x[c].astype(str)
d=x.rule_new_d-x.ds0; o=x.rule_new_o-x.op0
x['D_accept']=np.where(x.d_code=='ACCEPT',d,0)
x['D_reject']=np.where(x.d_code=='REJECT',d,0)
x['O_accept']=np.where(x.o_code=='ACCEPT',o,0)*(x.d_code=='REJECT')
x['O_reject']=np.where((x.o_code=='REJECT')&(x.d_code=='REJECT'),o,0)
x['overwrite']=(x.ds0-x.ds)+(x.op0-x.op)
x['realised']=x.dvar+x.ovar
chk=(x[['D_accept','D_reject','O_accept','O_reject','overwrite']].sum(axis=1)-x.realised).abs().max()
print('decomposition max residual:',chk)
# attempted moves blocked by the bound (REJECT at bound)
x['D_reject_blocked']=((x.d_code=='REJECT')&(x.ds0!=x.op0)&(d==0)).astype(int)
g=x.groupby(['model','condition','min','h','run'])[['D_accept','D_reject','O_accept','O_reject','overwrite','realised']].sum()
m=(g.groupby(['model','condition','min','h']).mean()/100).round(2)   # per agent: change in mean opinion over the run
m.to_csv(f'{HERE}/mechanism_split_mean_opinion.csv')
pd.set_option('display.width',200); print(m.to_string())
# upward vs downward components for the Figure-8 case
sel=x[(x.model=='llama')&(x.condition=='base')&(x['min']==0.5)&(x.h==0.0)]
for k in ['D_accept','D_reject','O_accept','O_reject','overwrite']:
    v=sel[k]; print(k,'up',int((v.clip(lower=0)).sum()/10),'down',int((-v.clip(upper=0)).sum()/10),'(per run)')
