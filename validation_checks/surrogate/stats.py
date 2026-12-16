import glob, os, re, sys
import numpy as np, pandas as pd
from scipy import stats
EXT, SIM, OUT = sys.argv[1:4]; x = np.arange(7)
def fm(T): return (T[:, -1] * x).sum(1) / 100
rows = []
for f in sorted(glob.glob(f'{SIM}/*.npy')):
    model, cond, var, m, h = re.match(r'(\w+?)_(\w+?)_(K\d(?:_loo)?)_min([\d.]+)_h([\d.]+)\.npy', os.path.basename(f)).groups()
    L = np.array([t for t in (np.load(g)['traj'] for g in sorted(glob.glob(f'{EXT}/{model}_{cond}_min{m}_h{h}_run*.npz'))) if len(t) == 101])
    a, b = fm(L.astype(float)), fm(np.load(f).astype(float))
    p = stats.ttest_ind(a, b, equal_var=False).pvalue if a.std() + b.std() > 0 else 1.0
    ks = stats.ks_2samp(a, b).pvalue
    rows.append(dict(model=model, cond=cond, var=var, min=m, h=h, p_welch=p, p_ks=ks))
R = pd.DataFrame(rows); R.to_csv(f'{OUT}/surrogate_tests.csv', index=False)
for k, g in R.groupby(['model', 'cond', 'var']):
    print(k, 'Welch p<0.05:', int((g.p_welch < .05).sum()), '/15', ' Bonferroni p<0.05/15:', int((g.p_welch < .05 / 15).sum()), '  KS p<0.05:', int((g.p_ks < .05).sum()))
print(R[(R.p_welch < .05) & R['var'].isin(['K0', 'K1'])].round(4).to_string(index=False))
