"""Extract per-interaction kernel data and per-iteration opinion counts from the LLM logs."""
import glob, json, re, sys, os, csv
import numpy as np
from multiprocessing import Pool
ROOT=os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # repository root (contains results/ and LLM_OD_model/)
OUT=sys.argv[1]; NET=sys.argv[2] if len(sys.argv)>2 else os.path.join(ROOT,'LLM_OD_model','data')
PAT=re.compile(r'results/(llama|gemma)_res_r1/theseus_(opinion_distr_)?theseus_same_.*?_(\d)_PAH-min([\d.]+)-h([\d.]+)\.jsonl$')
def edges(m,h):
    E={}
    for a,b in csv.reader(open(f'{NET}/min{m.replace(".","")}/PAH-min{m}-h{h}.csv')):
        E.setdefault(a,set()).add(b); E.setdefault(b,set()).add(a)
    return E
def work(name):
    mm=PAT.search(name); model,nb,run,m,h=mm.groups(); cond='neigh' if nb else 'base'
    E=edges(m,h)
    override=dict(x.split('=',1) for x in os.environ.get('OVERRIDE','').split(';') if x)
    if name in override: lines=open(override[name]).read().splitlines()   # completed run (R1.10)
    else:
        lines=open(os.path.join(ROOT,name)).read().splitlines()
    s0=json.loads(lines[0])['status']; agents=sorted(s0,key=lambda a:int(a[1:])); idx={a:i for i,a in enumerate(agents)}; N=len(agents)
    nbrs=[np.array([idx[b] for b in E[a]]) for a in agents]
    start=np.array([s0[a] for a in agents]); traj=[np.bincount(start,minlength=7)]
    rows=[]; cur_it=1
    for k,l in enumerate(lines[1:]):
        r=json.loads(l)
        if r['iteration']!=cur_it:      # new iteration: start state = state after previous iteration
            start=np.array([prev[a] for a in agents]); traj.append(np.bincount(start,minlength=7)); cur_it=r['iteration']
        ia=r['interacting_agents']; d=idx[ia['discussant']]; o=idx[ia['opponent']]; st=r['status']
        nc=np.bincount(start[nbrs[d]],minlength=7)
        rows.append([cur_it,d,o,start[d],start[o],st[ia['discussant']],st[ia['opponent']],*nc])
        prev=st
    traj.append(np.bincount(np.array([prev[a] for a in agents]),minlength=7))
    tag=f'{model}_{cond}_min{m}_h{h}_run{run}'
    np.savez_compressed(f'{OUT}/{tag}.npz',rows=np.array(rows,dtype=np.int16),traj=np.array(traj,dtype=np.int16))
    return tag,len(rows),len(traj)-1
if __name__=='__main__':
    names=sorted(os.path.relpath(p,ROOT) for p in glob.glob(os.path.join(ROOT,'results','*_res_r1','*.jsonl')) if PAT.search(os.path.relpath(p,ROOT)))
    os.makedirs(OUT,exist_ok=True)
    print(len(names),flush=True)
    with Pool(8) as p:
        for i,res in enumerate(p.imap_unordered(work,names)):
            if res[2]!=100 or i%100==0: print(i,res,flush=True)
