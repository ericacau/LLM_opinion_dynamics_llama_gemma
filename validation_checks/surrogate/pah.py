"""PAH (BA-homophily) generator following netin's PAH (Karimi et al. 2018) as used for the paper's networks.

- n nodes, round(n*f_m) minorities chosen uniformly at random;
- k seed nodes without edges; every later node adds k edges, one target at a time (no repeats),
  P(target t) proportional to h[class(s), class(t)] * (deg(t) + 1e-5);
- symmetric homophily h_mm = h_MM = h; h = 0 and h = 1 are replaced by 1e-5 and 1 - 1e-5 (netin calibration).
"""
import numpy as np
EPS = 1e-5
def calibrate(p): return EPS if p == 0 else 1 - EPS if p == 1 else p
def pah(n: int, k: int, f_m: float, h: float, rng: np.random.Generator):
    """Return (adjacency matrix, is_minority array)."""
    hh = calibrate(h); mix = np.array([[hh, 1 - hh], [1 - hh, hh]])
    n_m = n - int(round(n * (1 - f_m)))
    minority = np.zeros(n, int); minority[rng.choice(n, n_m, replace=False)] = 1
    A = np.zeros((n, n), np.int8); deg = np.zeros(n)
    for s in range(k, n):
        avail = np.ones(s, bool)
        for _ in range(k):
            w = mix[minority[s], minority[:s]] * (deg[:s] + EPS) * avail
            t = rng.choice(s, p=w / w.sum())
            A[s, t] = A[t, s] = 1; deg[s] += 1; deg[t] += 1; avail[t] = False
    return A, minority
