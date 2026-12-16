import pandas as pd, gc
import os
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)   # validation_checks/ and repository root
cols=['ds0','op0','d_kw','o_kw','d_cat','o_cat','d_code','o_code','d_ww','o_ww','d_strict','o_strict','rule_new_d','rule_new_o','strict_new_d','strict_new_o']
out={}
for m in ['llama','gemma']:
  for c in ['base','neighborhood']:
    x=pd.read_parquet(f'{HERE}/data/interactions.parquet',columns=cols,filters=[('model','==',m),('condition','==',c)])
    for k in ['d_kw','o_kw','d_cat','o_cat','d_code','o_code','d_ww','o_ww','d_strict','o_strict']:
        x[k]=x[k].astype(object)
    d=(x.rule_new_d!=x.strict_new_d).values; o=(x.rule_new_o!=x.strict_new_o).values
    a=d|o
    dm=x.d_cat.str.startswith('multi').values; om=x.o_cat.str.startswith('multi').values
    dAR=(x.d_kw.str.contains('accept')&x.d_kw.str.contains('reject')).values
    oAR=(x.o_kw.str.contains('accept')&x.o_kw.str.contains('reject')).values
    dmis=((x.d_code=='NONE')&x.d_ww.isin(['ACCEPT','REJECT'])).values
    omis=((x.o_code=='NONE')&x.o_ww.isin(['ACCEPT','REJECT'])).values
    dlab=(x.d_code!=x.d_strict).values
    dis=(x.ds0!=x.op0).sum()
    r=dict(N=len(x),disagree=dis,any_flip=a.sum(),pct_all=round(100*a.mean(),3),pct_dis=round(100*a.sum()/dis,3),
      any_flip_multi=(a&(dm|om)).sum(), any_flip_AR=(a&(dAR|oAR)).sum(),
      D_flip=d.sum(),D_multi=(d&dm).sum(),D_multi_AR=(d&dm&dAR).sum(),D_missed=(d&dmis).sum(),D_other=(d&~dm&~dmis).sum(),
      O_flip=o.sum(),O_due_D=(o&dlab).sum(),O_multi=(o&~dlab&om).sum(),O_multi_AR=(o&~dlab&om&oAR).sum(),O_missed=(o&~dlab&omis).sum(),O_other=(o&~dlab&~om&~omis).sum())
    out[(m,c)]=r
    print(m,c,flush=True)
    sel=x[o&~dlab&om]
    print(sel.groupby(['o_kw','o_code','o_strict']).size().sort_values(ascending=False).head(6))
    sel=x[d&dm]
    print(sel.groupby(['d_kw','d_code','d_strict']).size().sort_values(ascending=False).head(6))
    del x; gc.collect()
pd.set_option('display.width',250)
print(pd.DataFrame(out))
