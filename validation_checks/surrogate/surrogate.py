"""Surrogate opinion dynamics: the LLM is replaced by an empirical transition kernel estimated from the logs.

Protocol replicated from MonitorVLLM.iteration: each iteration agents are shuffled, each picks a uniform random
neighbor as Opponent, all debates use start-of-iteration opinions, results are written back in pair order
(Discussant then Opponent), last write wins.
Kernel outcome = (new_d - ds0, new_o - op0) in {-1,0,1}^2, conditioned on (ds0, op0[, neighborhood class]).
"""
import glob, os, re, sys, csv, json
import numpy as np
MIN_CELL = 20
NBMODE = 'paper'
NC = 5                      # fall back to the pair-only kernel below this many observations
rng = np.random.default_rng(42)
MINS, HS = ['0.5', '0.3', '0.1'], ['0.0', '0.25', '0.5', '0.75', '1.0']
OUTC = [(a, b) for a in (-1, 0, 1) for b in (-1, 0, 1)]     # 9 outcomes

def load(EXT):
    D = {}
    for f in sorted(glob.glob(f'{EXT}/*.npz')):
        model, cond, m, h, run = re.match(r'(\w+?)_(\w+?)_min([\d.]+)_h([\d.]+)_run(\d)', os.path.basename(f)).groups()
        z = np.load(f); D.setdefault((model, cond, m, h), {})[int(run)] = (z['rows'].astype(np.int64), z['traj'])
    return D

def nclass(ds, op, nc):
    """Paper's neighborhood class: 0 opposed, 1 mixed, 2 supporting (relative to a move toward the Opponent)."""
    x = np.arange(7)
    closer_o = (np.abs(x[None] - op[:, None]) < np.abs(x[None] - ds[:, None]))
    closer_d = (np.abs(x[None] - ds[:, None]) < np.abs(x[None] - op[:, None]))
    a = (nc * closer_o).sum(1); b = (nc * closer_d).sum(1)
    if NBMODE == 'frac5':
        f = a / np.maximum(nc.sum(1), 1)
        return np.minimum((f * 5).astype(int), 4)
    return np.where(a > b, 2, np.where(a == b, 1, 0))

def counts(rows, use_nb):
    ds, op = rows[:, 3], rows[:, 4]
    oc = (rows[:, 5] - ds + 1) * 3 + (rows[:, 6] - op + 1)
    assert oc.min() >= 0 and oc.max() <= 8
    c = nclass(ds, op, rows[:, 7:14]) if use_nb else np.zeros(len(rows), int)
    C = np.zeros((7, 7, NC, 9)); np.add.at(C, (ds, op, c, oc), 1)
    return C

def to_kernel(C):
    pair = C.sum(2, keepdims=True)                        # (7,7,1,9)
    n = C.sum(3, keepdims=True)
    K = np.where(n >= MIN_CELL, C / np.maximum(n, 1), pair / np.maximum(pair.sum(3, keepdims=True), 1))
    empty = K.sum(3) == 0; K[empty] = 0; K[..., 4][empty] = 1.0     # unseen pair: no change
    return np.cumsum(K, 3)

def network(m, h, NET):
    E = {}
    for a, b in csv.reader(open(f'{NET}/min{m.replace(".", "")}/PAH-min{m}-h{h}.csv')):
        E.setdefault(a, set()).add(b); E.setdefault(b, set()).add(a)
    agents = sorted(E, key=lambda a: int(a[1:])); ix = {a: i for i, a in enumerate(agents)}
    A = np.zeros((len(agents),) * 2, np.int64)
    for a, nb in E.items():
        for b in nb: A[ix[a], ix[b]] = 1
    return A

def simulate(K, A, s0, use_nb, iters=100):
    N = len(s0); deg = A.sum(1); nbr = [np.flatnonzero(A[i]) for i in range(N)]
    nbmat = np.full((N, deg.max()), -1)
    for i in range(N): nbmat[i, :deg[i]] = nbr[i]
    s = s0.copy(); traj = [np.bincount(s, minlength=7)]
    for _ in range(iters):
        order = rng.permutation(N)
        opp = nbmat[order, (rng.random(N) * deg[order]).astype(int)]
        ds, op = s[order], s[opp]
        c = nclass(ds, op, A[order] @ np.eye(7, dtype=np.int64)[s]) if use_nb else np.zeros(N, int)
        oc = (K[ds, op, c] < rng.random(N)[:, None]).sum(1).clip(0, 8)
        dd, od = np.array(OUTC)[oc].T
        who = np.stack([order, opp], 1).ravel(); val = np.stack([ds + dd, op + od], 1).ravel().clip(0, 6)
        rev_who, rev_val = who[::-1], val[::-1]
        u, first = np.unique(rev_who, return_index=True)
        s = s.copy(); s[u] = rev_val[first]
        traj.append(np.bincount(s, minlength=7))
    return np.array(traj)

if __name__ == '__main__':
    EXT, NET, OUT = sys.argv[1], sys.argv[2], sys.argv[3]
    RUNS = int(sys.argv[4]) if len(sys.argv) > 4 else 100
    ONLY_K2 = len(sys.argv) > 5 and sys.argv[5] == 'k2'
    os.makedirs(OUT, exist_ok=True); D = load(EXT)
    if ONLY_K2: NBMODE = 'frac5'
    for model in ['llama', 'gemma']:
        for cond in ['base', 'neigh']:
            cfgs = [(m, h) for m in MINS for h in HS]
            Cn = {mh: sum(counts(r, True) for r, _ in D[(model, cond, *mh)].values()) for mh in cfgs}
            tot = sum(Cn.values())
            variants = {} if ONLY_K2 else {'K0': (False, False), 'K0_loo': (False, True)}
            if cond == 'neigh' and not ONLY_K2: variants.update({'K1': (True, False), 'K1_loo': (True, True)})
            if cond == 'neigh' and ONLY_K2: variants.update({'K2': (True, False), 'K2_loo': (True, True)})
            if not variants: continue
            for name, (use_nb, loo) in variants.items():
                for mh in cfgs:
                    C = (tot - Cn[mh]) if loo else tot
                    if not use_nb: C = C.sum(2, keepdims=True).repeat(NC, 2) / NC   # pair-only: same row for each class
                    K = to_kernel(C); A = network(*mh, NET)
                    r1 = D[(model, cond, *mh)][0][0]; it1 = r1[r1[:, 0] == 1]
                    s0 = np.zeros(len(A), int); s0[it1[:, 1]] = it1[:, 3]
                    T = np.array([simulate(K, A, s0, use_nb) for _ in range(RUNS)])
                    np.save(f'{OUT}/{model}_{cond}_{name}_min{mh[0]}_h{mh[1]}.npy', T.astype(np.int16))
                print(model, cond, name, 'done', flush=True)
