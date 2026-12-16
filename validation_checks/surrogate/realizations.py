"""Run the surrogate kernel on new PAH realizations (N = 100) and on larger populations (N = 1000).

Each output file also stores the networks it used: edges (realization, edge, 2) and minority (realization, node),
where minority = 1 marks the Strongly Agree group.
"""
import sys, os, zlib
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
import surrogate as S
from pah import pah
EXT, OUT, N, REAL, RUNS = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5])
os.makedirs(OUT, exist_ok=True)
D = S.load(EXT); x = np.arange(7)
for model, cond, var in [('llama', 'base', 'K0'), ('llama', 'neigh', 'K1'), ('gemma', 'base', 'K0'), ('gemma', 'neigh', 'K1')]:
    if os.environ.get('ONLY') and os.environ['ONLY'] != f'{model}|{cond}': continue
    use_nb = var == 'K1'
    C = sum(S.counts(r, True) for mh in [(m, h) for m in S.MINS for h in S.HS] for r, _ in D[(model, cond, *mh)].values())
    if not use_nb: C = C.sum(2, keepdims=True).repeat(S.NC, 2) / S.NC
    K = S.to_kernel(C)
    for m in S.MINS:
        for h in S.HS:
            rng = np.random.default_rng(zlib.crc32(f"{model}|{cond}|{m}|{h}|{N}".encode()))
            S.rng = rng
            fin = np.zeros((REAL, RUNS)); traj = np.zeros((REAL, 101)); dist = np.zeros((REAL, 7)); edges = []; minority = []
            for r in range(REAL):
                A, mino = pah(N, 3, float(m), float(h), rng); A = A.astype(np.int64)
                s0 = np.where(mino == 1, 6, 0)
                edges.append(np.argwhere(np.triu(A))); minority.append(mino)
                T = np.array([S.simulate(K, A, s0, use_nb) for _ in range(RUNS)]).astype(float)
                mt = (T * x).sum(2) / N
                fin[r] = mt[:, -1]; traj[r] = mt.mean(0); dist[r] = T[:, -1].mean(0) / N
            np.savez_compressed(f'{OUT}/{model}_{cond}_N{N}_min{m}_h{h}.npz', fin=fin, traj=traj, dist=dist,
                                edges=np.array(edges, dtype=np.int16), minority=np.array(minority, dtype=np.int8))
        print(model, cond, m, 'done', flush=True)
