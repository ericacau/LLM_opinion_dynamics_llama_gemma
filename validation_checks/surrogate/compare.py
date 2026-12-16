import glob, os, re, sys
import numpy as np, pandas as pd
EXT, SIM, OUT = sys.argv[1:4]
x = np.arange(7)
def llm(model, cond, m, h):
    T = []
    for f in sorted(glob.glob(f'{EXT}/{model}_{cond}_min{m}_h{h}_run*.npz')):
        t = np.load(f)['traj']
        if len(t) == 101: T.append(t)            # drop the truncated run (R1.10)
    return np.array(T)
rows = []
for f in sorted(glob.glob(f'{SIM}/*.npy')):
    model, cond, var, m, h = re.match(r'(\w+?)_(\w+?)_(K\d(?:_loo)?)_min([\d.]+)_h([\d.]+)\.npy', os.path.basename(f)).groups()
    S = np.load(f).astype(float); L = llm(model, cond, m, h).astype(float)
    ms = (S * x).sum(2) / 100; ml = (L * x).sum(2) / 100            # mean opinion per run, per iteration
    ps = S[:, -1].mean(0) / 100; pl = L[:, -1].mean(0) / 100          # final distribution
    lo, hi = np.percentile(ms[:, -1], [2.5, 97.5])
    rows.append(dict(model=model, cond=cond, var=var, min=float(m), h=float(h), n_llm=len(L),
        llm_final=ml[:, -1].mean(), sur_final=ms[:, -1].mean(), diff=ms[:, -1].mean() - ml[:, -1].mean(),
        rmse_traj=np.sqrt(((ms.mean(0) - ml.mean(0)) ** 2).mean()), tv_final=0.5 * np.abs(ps - pl).sum(),
        llm_in_band=lo <= ml[:, -1].mean() <= hi,
        llm_pos=pl[4:].sum(), sur_pos=ps[4:].sum(), llm_ext=pl[[0, 6]].sum(), sur_ext=ps[[0, 6]].sum()))
R = pd.DataFrame(rows); R.to_csv(f'{OUT}/surrogate_vs_llm.csv', index=False)
pd.set_option('display.width', 220)
for (model, cond, var), g in R.groupby(['model', 'cond', 'var']):
    r = np.corrcoef(g.llm_final, g.sur_final)[0, 1]
    print(f'{model:6}{cond:6}{var:7} corr(final mean, 15 cfgs)={r:5.2f}  mean|diff|={g["diff"].abs().mean():.2f}  max|diff|={g["diff"].abs().max():.2f}  '
          f'mean TV={g.tv_final.mean():.2f}  LLM in 95% band: {int(g.llm_in_band.sum())}/15')
print()
print(R[R['var'].isin(['K0', 'K1'])].round(2).to_string(index=False))
