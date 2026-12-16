"""Compare surrogate outcomes across new network realizations, the paper's networks, the LLM runs, and N = 1000."""
import glob, sys
import numpy as np, pandas as pd
from scipy import stats
EXT, SIM, REAL, OUT = sys.argv[1:5]; x = np.arange(7)
MINS, HS = ['0.5', '0.3', '0.1'], ['0.0', '0.25', '0.5', '0.75', '1.0']
VAR = {'base': 'K0', 'neigh': 'K1'}
def llm_final(model, cond, m, h):
    T = [t for t in (np.load(f)['traj'] for f in sorted(glob.glob(f'{EXT}/{model}_{cond}_min{m}_h{h}_run*.npz'))) if len(t) == 101]
    return np.array([(t[-1] * x).sum() / 100 for t in T])
rows = []
for model in ['llama', 'gemma']:
    for cond in ['base', 'neigh']:
        for m in MINS:
            for h in HS:
                z = np.load(f'{REAL}/{model}_{cond}_N100_min{m}_h{h}.npz'); fin = z['fin']           # [real, runs]
                real_means = fin.mean(1)
                orig = np.load(f'{SIM}/{model}_{cond}_{VAR[cond]}_min{m}_h{h}.npy').astype(float)
                orig_runs = (orig[:, -1] * x).sum(1) / 100
                L = llm_final(model, cond, m, h)
                big = np.load(f'{REAL}/{model}_{cond}_N1000_min{m}_h{h}.npz')['fin'] if glob.glob(f'{REAL}/{model}_{cond}_N1000_min{m}_h{h}.npz') else None
                lo, hi = np.percentile(real_means, [5, 95])
                rows.append(dict(model=model, cond=cond, min=float(m), h=float(h),
                    llm=L.mean(), sur_orig=orig_runs.mean(), real_mean=real_means.mean(), real_sd=real_means.std(ddof=1),
                    real_p5=lo, real_p95=hi, within_sd=fin.std(1, ddof=1).mean(), orig_runs_sd=orig_runs.std(ddof=1),
                    orig_pct=(real_means < orig_runs.mean()).mean() * 100, llm_in_real=lo <= L.mean() <= hi,
                    N1000_mean=big.mean() if big is not None else np.nan, N1000_sd_real=big.mean(1).std(ddof=1) if big is not None else np.nan))
R = pd.DataFrame(rows); R.to_csv(f'{OUT}/realizations_summary.csv', index=False)
pd.set_option('display.width', 250)
print(R.round(2).to_string(index=False))
print()
for (model, cond), g in R.groupby(['model', 'cond']):
    ratio = (g.real_sd / g.within_sd.replace(0, np.nan)).median()
    print(f'{model:6}{cond:6} median between-real SD={g.real_sd.median():.2f}  within-real run SD={g.within_sd.median():.2f}  ratio={ratio:.2f} | '
          f'paper network inside 5-95% of realizations: {int(((g.sur_orig >= g.real_p5) & (g.sur_orig <= g.real_p95)).sum())}/15 | '
          f'LLM inside: {int(g.llm_in_real.sum())}/15 | max |N1000 - N100| = {np.nanmax(np.abs(g.N1000_mean - g.real_mean)):.2f}')
# qualitative ordering by h within each min: does each realization preserve the paper's ordering?
print('\nRank agreement of final mean across h (per min), realizations vs paper network (Spearman of realization-mean ordering):')
for model in ['llama', 'gemma']:
    for cond in ['base', 'neigh']:
        out = []
        for m in MINS:
            g = R[(R.model == model) & (R['cond'] == cond) & (R['min'] == float(m))].sort_values('h')
            out.append(f'min {m}: rho={stats.spearmanr(g.real_mean, g.sur_orig)[0]:.2f}')
        print(f'  {model} {cond}: ' + '; '.join(out))
