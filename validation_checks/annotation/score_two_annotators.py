import csv, os, sys, collections
KEY=os.path.join(os.path.dirname(os.path.abspath(__file__)),'annotation_key.csv')
eff=lambda l:{'ACCEPT':'toward','REJECT':'away'}.get(l,'no_change')
def kappa(a,b):
    n=len(a); po=sum(x==y for x,y in zip(a,b))/n
    cats=set(a)|set(b); pe=sum((a.count(c)/n)*(b.count(c)/n) for c in cats)
    return (po-pe)/(1-pe) if pe<1 else 1.0
key={r['item_id']:r for r in csv.DictReader(open(KEY))}
sheets=[{r['item_id']:r['human_label'].strip().upper() for r in csv.DictReader(open(p))} for p in sys.argv[1:]]
h=sheets[0]
if len(sheets)==2:
    ids=sorted(h); a=[h[i] for i in ids]; b=[sheets[1][i] for i in ids]
    print(f"Inter-annotator exact: agree={sum(x==y for x,y in zip(a,b))/len(a):.3f} kappa={kappa(a,b):.3f}")
    ae=[eff(x) for x in a]; be=[eff(x) for x in b]
    print(f"Inter-annotator effect-level: agree={sum(x==y for x,y in zip(ae,be))/len(a):.3f} kappa={kappa(ae,be):.3f}")
    dis=[i for i in ids if h[i]!=sheets[1][i]]
    print('disagreements:',[(i,h[i],sheets[1][i]) for i in dis])
    h={i:h[i] for i in ids if h[i]==sheets[1][i]}
    print('scoring on',len(h),'agreed items')
rows=collections.defaultdict(list)
for i,lab in h.items():
    k=key[i]; rows[(k['stratum'],k['model'],k['condition'])].append((k,lab))
print(f"{'stratum':10}{'model':7}{'cond':14}{'n':>4}{'code_eff':>9}{'code_exact':>11}{'strict_eff':>11}")
for g in sorted(rows):
    L=rows[g]; n=len(L)
    ce=sum(eff(k['code_label'])==eff(l) for k,l in L)/n
    cx=sum(k['code_label']==l for k,l in L)/n
    se=sum(eff(k['strict_label'])==eff(l) for k,l in L)/n
    print(f"{g[0]:10}{g[1]:7}{g[2]:14}{n:4}{ce:9.3f}{cx:11.3f}{se:11.3f}")
for st in ['random_D','random_O','hard_D','hard_O']:
    L=[(k,l) for g,v in rows.items() if g[0]==st for k,l in v]
    if not L: continue
    for m in ['llama','gemma',None]:
        S=[(k,l) for k,l in L if m is None or k['model']==m]
        if not S: continue
        c=[eff(k['code_label']) for k,_ in S]; u=[eff(l) for _,l in S]
        print(f"{st} {m or 'all'}: n={len(S)} effect agreement={sum(x==y for x,y in zip(c,u))/len(S):.3f} kappa={kappa(c,u):.3f}")
    conf=collections.Counter((k['code_label'],l) for k,l in L)
    print('  confusion (code,human):',dict(conf))
print('\nerrors (code effect != human effect):')
for i,lab in sorted(h.items()):
    k=key[i]
    if eff(k['code_label'])!=eff(lab): print(' ',i,k['stratum'],k['model'],k['condition'],k['role'],'code=',k['code_label'],'strict=',k['strict_label'],'human=',lab)
