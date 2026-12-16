"""Mean-opinion trajectories: LLM runs (solid) vs surrogate kernel (dashed), per model/condition/min, h as ordinal hue."""
import glob, sys
import numpy as np, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
EXT, SIM, OUT = sys.argv[1:4]; x = np.arange(7)
HS = ['0.0', '0.25', '0.5', '0.75', '1.0']; MINS = ['0.5', '0.3', '0.1']
COL = ['#84b9f3', '#519ced', '#257de0', '#1b64be', '#0e3d7e']     # ordinal blue ramp, h = 0 -> 1
ROWS = [('llama', 'base', 'K0', 'Llama, base'), ('llama', 'neigh', 'K1', 'Llama, neighborhood'),
        ('gemma', 'base', 'K0', 'Gemma, base'), ('gemma', 'neigh', 'K1', 'Gemma, neighborhood')]
def mean_traj(T): return ((T * x).sum(2) / 100).mean(0)
plt.rcParams.update({'font.size': 8, 'axes.spines.top': False, 'axes.spines.right': False, 'axes.edgecolor': '#888', 'axes.labelcolor': '#333', 'xtick.color': '#555', 'ytick.color': '#555'})
fig, ax = plt.subplots(4, 3, figsize=(7.2, 8.2), sharex=True, sharey=True)
for r, (model, cond, var, lab) in enumerate(ROWS):
    for c, m in enumerate(MINS):
        a = ax[r, c]; a.grid(axis='y', color='#e6e6e6', lw=0.6); a.set_ylim(0, 6); a.set_yticks([0, 3, 6])
        for k, h in enumerate(HS):
            L = np.array([t for t in (np.load(f)['traj'] for f in sorted(glob.glob(f'{EXT}/{model}_{cond}_min{m}_h{h}_run*.npz'))) if len(t) == 101]).astype(float)
            S = np.load(f'{SIM}/{model}_{cond}_{var}_min{m}_h{h}.npy').astype(float)
            a.plot(mean_traj(L), color=COL[k], lw=2, solid_capstyle='round')
            a.plot(mean_traj(S), color=COL[k], lw=1.4, ls=(0, (3, 2)))
        if r == 0: a.set_title(f'{int(round(100*(1-float(m))))}/{int(round(100*float(m)))} (min = {m})', fontsize=8.5)
        if c == 0: a.set_ylabel(f'{lab}\nmean opinion')
        if r == 3: a.set_xlabel('iteration')
hand = [Line2D([], [], color=COL[k], lw=2, label=f'h = {float(h):g}') for k, h in enumerate(HS)]
hand += [Line2D([], [], color='#444', lw=2, label='LLM (mean of runs)'), Line2D([], [], color='#444', lw=1.4, ls=(0, (3, 2)), label='surrogate kernel (mean of 100 runs)')]
fig.legend(handles=hand, loc='lower center', ncol=4, frameon=False, fontsize=7.5, bbox_to_anchor=(0.5, -0.005))
fig.tight_layout(rect=(0, 0.05, 1, 1)); fig.savefig(f'{OUT}/surrogate_vs_llm.pdf', bbox_inches='tight'); fig.savefig(f'{OUT}/surrogate_vs_llm.png', dpi=160, bbox_inches='tight')
