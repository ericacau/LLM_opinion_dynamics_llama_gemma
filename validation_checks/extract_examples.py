import pandas as pd, json, glob, os
import os
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)   # validation_checks/ and repository root
cols=['model','condition','file','line_no','d_placeholder','d_code','d_ww','o_code','o_ww','ds0','op0']
x=pd.read_parquet(f'{HERE}/data/interactions.parquet',columns=cols,filters=[('model','==','llama'),('condition','==','base')])
x=x.astype({c:object for c in ['d_code','d_ww','file']})
a=x[(x.d_code=='NONE')&(x.d_ww=='ACCEPT')].sample(2,random_state=1)
g=pd.read_parquet(f'{HERE}/data/interactions.parquet',columns=cols,filters=[('model','==','gemma')])
g=g.astype({c:object for c in ['d_placeholder','file','o_code','o_ww','condition']})
b=g[g.d_placeholder!='']
c=g[(g.condition=='base')&(g.o_code=='NONE')&(g.o_ww.isin(['ACCEPT','REJECT']))&(g.ds0!=g.op0)].sample(2,random_state=1)
def find(f):
    h=glob.glob(f'{ROOT}/results/*_res_r1/{f}')
    return h[0] if h else None
for df,field in [(a,'discussant_answer'),(b,'discussant_answer'),(c,'opponent_answer')]:
    for _,r in df.iterrows():
        p=find(r.file); 
        if not p: print('nofile',r.file); continue
        with open(p) as fh:
            for i,l in enumerate(fh,0):
                if i==r.line_no: rec=json.loads(l); break
        t=rec.get(field) or ''
        print('====',r.model,r.condition,field,r.file,r.line_no); print(repr(t[-500:]) if field!='discussant_answer' or True else t)
