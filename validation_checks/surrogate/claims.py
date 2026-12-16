"""Check the paper's qualitative claims realization by realization (surrogate, N = 100 and N = 1000)."""
import sys, numpy as np
REAL = sys.argv[1]
def rm(model, cond, m, h, N=100): return np.load(f'{REAL}/{model}_{cond}_N{N}_min{m}_h{h}.npz')['fin'].mean(1)
def p_gt(a, b): return (a[:, None] > b[None, :]).mean()
init = {'0.5': 3.0, '0.3': 1.8, '0.1': 0.6}
for N in [100, 1000]:
    print(f'--- N = {N}')
    for model, cond in [('llama', 'base'), ('llama', 'neigh'), ('gemma', 'neigh')]:
        for m in ['0.3', '0.1']:
            print(f'{model} {cond} min {m}: P[mean(h=0) > mean(h=0.5)] = {p_gt(rm(model,cond,m,"0.0",N), rm(model,cond,m,"0.5",N)):.2f}; '
                  f'P[mean(h=0) > mean(h=1)] = {p_gt(rm(model,cond,m,"0.0",N), rm(model,cond,m,"1.0",N)):.2f}')
    g = np.concatenate([rm('gemma', 'base', m, h, N) - init[m] for m in init for h in ['0.0', '0.25', '0.5', '0.75', '1.0']])
    print(f'gemma base: max |shift| over all realizations = {np.abs(g).max():.2f}')
    for m in init:
        print(f'gemma neigh min {m}: h=0 realizations with shift > 3: {(rm("gemma","neigh",m,"0.0",N) - init[m] > 3).mean():.2f};  h=1 max shift {np.abs(rm("gemma","neigh",m,"1.0",N) - init[m]).max():.2f}')
    for cond in ['base', 'neigh']:
        sh = rm('llama', cond, '0.5', '0.0', N) - 3
        print(f'llama {cond} balanced h=0: positive shift in {(sh > 0).mean():.2f} of realizations, mean {sh.mean():.2f}')
