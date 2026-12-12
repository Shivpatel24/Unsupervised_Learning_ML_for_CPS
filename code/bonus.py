import numpy as np, pandas as pd, json, warnings; warnings.filterwarnings('ignore')
from scipy import stats
from sklearn.cluster import SpectralClustering
from sklearn.metrics import adjusted_rand_score as ari
from common import *
rng = np.random.default_rng(SEED); d = pd.read_pickle(os.path.join(OUT, 'scored.pkl')); L = pd.read_pickle(os.path.join(OUT, 'labels.pkl')); d['km'] = L.km.values
W = np.load(os.path.join(OUT, 'W.npy')); gids = np.load(os.path.join(OUT, 'gids.npy')); gi = d.grid.map({g: i for i, g in enumerate(gids)}).values; G = len(gids); R = {}
# (1) regime Markov chain over consecutive seconds
nx = d.groupby('drv').km.shift(-1); ok = d.contig.shift(-1).fillna(False).astype(bool) & nx.notna(); T = pd.crosstab(d.km[ok], nx[ok].astype(int), normalize='index').values
R['P_stay'] = np.diag(T).round(3).tolist(); R['P_brake_to_accel'] = float(T[5, 1]); R['P_brake_to_brake'] = float(T[5, 5]); print(np.round(T, 2))
# harsh-event persistence: run lengths of flagged seconds
fl = d.flag.values; runs = []; c = 0
for f, c_ in zip(fl, d.contig.values):
    if f and (c == 0 or c_): c += 1
    else:
        if c: runs.append(c)
        c = 1 if f else 0
R['mean_run_flagged'] = float(np.mean(runs)); R['frac_flag_in_run>1'] = float(np.mean(np.array(runs) > 1))
# (2) graph Laplacian smoothing of grid risk, reproducibility across disjoint driver halves
A = (W > 0).astype(float); Lap = np.diag(A.sum(1)) - A; e = d.e.values; di = d.drv.values - 1
def risk(drs, lam):
    m = np.isin(di, drs); n_ = np.bincount(gi[m], minlength=G); s_ = np.bincount(gi[m], e[m], G); r = (s_ + 5 * e.mean()) / (n_ + 5)
    return np.linalg.solve(np.eye(G) + lam * Lap, r) if lam > 0 else r, n_
res = {l: [] for l in [0, .25, .5, 1, 2]}
for rep in range(30):
    p = rng.permutation(20); a, b = p[:10], p[10:]; _, nb = risk(b, 0); _, na = risk(a, 0); ok = (na >= 3) & (nb >= 3)
    rb, _ = risk(b, 0)
    for l in res: ra, _ = risk(a, l); res[l].append(stats.spearmanr(ra[ok], rb[ok])[0])
R['smooth_repro'] = {str(l): float(np.mean(v)) for l, v in res.items()}; print(R['smooth_repro'])
# (3) spectral clustering of grid graph vs behaviour-based grid types
gt = pd.read_pickle(os.path.join(OUT, 'gridtypes.pkl')); el = gt['elig']; Wk = W[np.ix_(el, el)] + 1e-6
sc = SpectralClustering(4, affinity='precomputed', random_state=SEED).fit_predict(Wk); R['ari_spectral_vs_types'] = float(ari(sc, gt['gt'])); print(R)
json.dump(R, open(os.path.join(OUT, 'Rb.json'), 'w'), indent=1)
