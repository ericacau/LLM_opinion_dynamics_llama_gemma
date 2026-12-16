"""Final mean opinion vs h: new network realizations (dots), paper network (open circle), LLM runs (filled), N = 1000 (diamond)."""
import sys, glob, numpy as np, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
EXT, SIM, REAL, OUT = sys.argv[1:5]; x = np.arange(7)
HS = ['0.0', '0.25', '0.5', '0.75', '1.0']; MINS = ['0.5', '0.3', '0.1']; VAR = {'base': 'K0', 'neigh': 'K1'}
ROWS = [('llama', 'base', 'Llama, base'), ('llama', 'neigh', 'Llama, neighborhood'), ('gemma', 'base', 'Gemma, base'), ('gemma', 'neigh', 'Gemma, neighborhood')]
BLUE, ORANGE, INK = '#2370cd', '#e8710a', '#222222'
plt.rcParams.update({'font.size': 8, 'axes.spines.top': False, 'axes.spines.right': False, 'axes.edgecolor': '#888', 'xtick.color': '#555', 'ytick.color': '#555'})
fig, ax = plt.subplots(4, 3, figsize=(7.2, 8.2), sharex=True, sharey=True)
rng = np.random.default_rng(0)
for r, (model, cond, lab) in enumerate(ROWS):
    for c, m in enumerate(MINS):
        a = ax[r, c]; a.grid(axis='y', color='#e6e6e6', lw=0.6); a.set_ylim(0, 6); a.set_yticks([0, 3, 6]); a.set_xticks(range(5)); a.set_xticklabels(['0', '.25', '.5', '.75', '1'])
        for k, h in enumerate(HS):
            rm = np.load(f'{REAL}/{model}_{cond}_N100_min{m}_h{h}.npz')['fin'].mean(1)
            a.scatter(k + rng.uniform(-0.18, 0.18, len(rm)), rm, s=9, color=BLUE, alpha=0.45, lw=0, zorder=2)
            o = np.load(f'{SIM}/{model}_{cond}_{VAR[cond]}_min{m}_h{h}.npy').astype(float); o = ((o[:, -1] * x).sum(1) / 100).mean()
            a.scatter(k + 0.3, o, s=34, facecolor='white', edgecolor=BLUE, lw=1.6, zorder=3)
            L = [t for t in (np.load(f)['traj'] for f in sorted(glob.glob(f'{EXT}/{model}_{cond}_min{m}_h{h}_run*.npz'))) if len(t) == 101]
            a.scatter(k + 0.3, np.mean([(t[-1] * x).sum() / 100 for t in L]), s=16, color=INK, zorder=4)
            b = np.load(f'{REAL}/{model}_{cond}_N1000_min{m}_h{h}.npz')['fin'].mean()
            a.scatter(k - 0.3, b, s=30, marker='D', color=ORANGE, edgecolor='white', lw=0.8, zorder=4)
        if r == 0: a.set_title(f'{int(round(100*(1-float(m))))}/{int(round(100*float(m)))} (min = {m})', fontsize=8.5)
        if c == 0: a.set_ylabel(f'{lab}\nfinal mean opinion')
        if r == 3: a.set_xlabel('homophily h')
hand = [Line2D([], [], ls='', marker='o', ms=4, color=BLUE, alpha=0.6, label='surrogate, 20 new networks (N = 100)'),
        Line2D([], [], ls='', marker='o', ms=6, mfc='white', mec=BLUE, mew=1.6, label="surrogate, paper's network"),
        Line2D([], [], ls='', marker='o', ms=4.5, color=INK, label="LLM runs, paper's network"),
        Line2D([], [], ls='', marker='D', ms=5, color=ORANGE, mec='white', label='surrogate, 5 new networks (N = 1000)')]
fig.legend(handles=hand, loc='lower center', ncol=2, frameon=False, fontsize=7.5, bbox_to_anchor=(0.5, -0.005))
fig.tight_layout(rect=(0, 0.055, 1, 1)); fig.savefig(f'{OUT}/realizations.pdf', bbox_inches='tight'); fig.savefig(f'{OUT}/realizations.png', dpi=160, bbox_inches='tight')
