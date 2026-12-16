import glob, os, json, re, csv, collections, sys, statistics as st
HERE=os.path.dirname(os.path.abspath(__file__)); ROOT=os.path.dirname(os.path.dirname(HERE))   # repository root
os.makedirs(f'{HERE}/out',exist_ok=True)
def edges(m,h):
    E=collections.defaultdict(set)
    for a,b in csv.reader(open(f'{ROOT}/LLM_OD_model/data/min{m.replace(".","")}/PAH-min{m}-h{h}.csv')):
        E[a].add(b); E[b].add(a)
    return E
pat={'llama_base':re.compile(r'results/llama_res_r1/theseus_theseus_same_meta-llama_Llama-3\.2-3B-Instruct_(\d)_PAH-min([\d.]+)-h([\d.]+)\.jsonl$'),
     'gemma_neigh':re.compile(r'results/gemma_res_r1/theseus_opinion_distr_theseus_same_google_gemma-3-4b-it_(\d)_PAH-min([\d.]+)-h([\d.]+)\.jsonl$'),
     'llama_neigh':re.compile(r'results/llama_res_r1/theseus_opinion_distr_theseus_same_meta-llama_Llama-3\.2-3B-Instruct_(\d)_PAH-min([\d.]+)-h([\d.]+)\.jsonl$')}
cond=sys.argv[1]
out=open(f'{HERE}/out/agents_{cond}.csv','w'); w=csv.writer(out)
w.writerow(['min','h','run','agent','group','degree','start','end','times_opp','n_iter'])
it1=open(f'{HERE}/out/iter1_{cond}.csv','w'); w1=csv.writer(it1)
w1.writerow(['min','h','run','ds0','op0','opp_degree','disc_degree','dvar_rule_sign'])
for name in sorted(os.path.relpath(p,ROOT) for p in glob.glob(f'{ROOT}/results/*_res_r1/*.jsonl')):
    mm=pat[cond].search(name)
    if not mm or name.startswith('__MACOSX'): continue
    run,m,h=mm.groups(); E=edges(m,h); deg={a:len(v) for a,v in E.items()}
    lines=open(f'{ROOT}/{name}').read().splitlines()
    s0=json.loads(lines[0])['status']; last=s0; opp=collections.Counter()
    N=len(s0)
    for i,l in enumerate(lines[1:]):
        r=json.loads(l); ia=r['interacting_agents']; opp[ia['opponent']]+=1
        if i<N:
            dis_txt=(r.get('discussant_answer') or '').lower().split()
            lab='R' if 'reject' in dis_txt else ('A' if 'accept' in dis_txt else 'N')
            w1.writerow([m,h,run,s0[ia['discussant']],s0[ia['opponent']],deg[ia['opponent']],deg[ia['discussant']],lab])
        last=r['status']
    for a in s0:
        w.writerow([m,h,run,a,'pos' if s0[a]==6 else 'neg',deg[a],s0[a],last[a],opp[a],(len(lines)-1)//N])
    print(name.split('/')[-1],flush=True)
