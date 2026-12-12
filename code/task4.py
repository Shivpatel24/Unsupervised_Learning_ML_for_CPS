import numpy as np, pandas as pd, json, time, warnings; warnings.filterwarnings('ignore')
from scipy import stats
from sklearn.ensemble import IsolationForest
from sklearn.svm import OneClassSVM
from sklearn.neighbors import LocalOutlierFactor
from sklearn.mixture import GaussianMixture
from sklearn.neural_network import MLPRegressor
from sklearn.metrics import roc_auc_score
from common import *; from ctxscore import Ctx
rng = np.random.default_rng(SEED)
d0 = load(); W = np.load(os.path.join(OUT, 'W.npy')); gids = np.load(os.path.join(OUT, 'gids.npy'))
_, SC, cols = feat_matrix(d0)          # fixed scaling from clean data
METHODS = ['Ours', 'Ours-noctx', 'IForest', 'OCSVM', 'LOF', 'GMM', 'AutoEnc']
def fit_score_baseline(name, Xtr, Xte, seed=SEED):
    if name == 'IForest': return -IsolationForest(n_estimators=200, random_state=seed).fit(Xtr).score_samples(Xte)
    if name == 'OCSVM':
        sub = np.random.default_rng(seed).choice(len(Xtr), min(2500, len(Xtr)), replace=False); return -OneClassSVM(nu=0.05, gamma='scale').fit(Xtr[sub]).decision_function(Xte)
    if name == 'LOF': return -LocalOutlierFactor(n_neighbors=35, novelty=True).fit(Xtr).score_samples(Xte)
    if name == 'GMM': return -GaussianMixture(6, covariance_type='full', reg_covar=1e-3, random_state=seed).fit(Xtr).score_samples(Xte)
    if name == 'AutoEnc':
        ae = MLPRegressor(hidden_layer_sizes=(8, 2, 8), max_iter=150, random_state=seed, early_stopping=False).fit(Xtr, Xtr); return ((ae.predict(Xte) - Xte) ** 2).sum(1)
def derive(d):
    d = d.copy(); g = d.groupby('drv')
    for c, j in [('a_lon_g', 'j_lon'), ('a_lat_g', 'j_lat')]: d[j] = np.where(d.contig, g[c].diff(), 0.0)
    d['a_lon_pos_g'] = d.a_lon_g.clip(lower=0); d['a_lon_neg_g'] = (-d.a_lon_g).clip(lower=0); return d
def all_scores(d, folds=5, seed=SEED):
    """Out-of-fold (grouped by driver) scores for every method."""
    X, _, _ = feat_matrix(d, SC); di = d.drv.values - 1; perm = np.random.default_rng(seed).permutation(20); fold = (np.argsort(perm) % folds)[di]
    out = {m: np.zeros(len(d)) for m in METHODS}; C = Ctx(d, W, gids); out['Ours'] = C.lodo(); out['Ours-noctx'] = C.lodo(ctx=False)
    for f in range(folds):
        tr, te = fold != f, fold == f
        for m in METHODS[2:]: out[m][te] = fit_score_baseline(m, X[tr], X[te], seed)
    return out
if __name__ == '__main__':
    R = {}; t0 = time.time()
    S = all_scores(d0); print('scores', time.time() - t0)
    df = pd.DataFrame(S); df.to_pickle(os.path.join(OUT, 't4_scores.pkl'))
    # ---- (b1) rank agreement + top-k overlap
    sp = df.corr('spearman'); kt = pd.DataFrame(index=METHODS, columns=METHODS, dtype=float); sub = rng.choice(len(df), 4000, replace=False)
    for a in METHODS:
        for b in METHODS: kt.loc[a, b] = stats.kendalltau(df[a].values[sub], df[b].values[sub])[0]
    top = {m: df[m] >= df[m].quantile(.975) for m in METHODS}; jac = pd.DataFrame([[ (top[a] & top[b]).sum() / (top[a] | top[b]).sum() for b in METHODS] for a in METHODS], index=METHODS, columns=METHODS)
    print(sp.round(2)); print(kt.round(2)); print(jac.round(2)); R['spearman'] = sp.round(3).to_dict(); R['kendall'] = kt.round(3).to_dict(); R['jaccard'] = jac.round(3).to_dict()
    # ---- (b2) stability: two fits on disjoint halves of the other drivers, scored on the held-out driver
    X, _, _ = feat_matrix(d0, SC); di = d0.drv.values - 1; C = Ctx(d0, W, gids); stab = {m: [] for m in METHODS}; stabJ = {m: [] for m in METHODS}
    for k in range(20):
        ix = np.where(di == k)[0]; oth = rng.permutation(np.delete(np.arange(20), k)); hA, hB = oth[:9], oth[9:18]; sc = {}
        for tag, h in [('A', hA), ('B', hB)]:
            tr = np.isin(di, h); sc[tag] = {'Ours': C.fit_score(h, ix), 'Ours-noctx': C.fit_score(h, ix, ctx=False)}
            for m in METHODS[2:]: sc[tag][m] = fit_score_baseline(m, X[tr], X[ix], SEED)
        for m in METHODS:
            stab[m].append(stats.spearmanr(sc['A'][m], sc['B'][m])[0]); a, b = sc['A'][m] >= np.quantile(sc['A'][m], .95), sc['B'][m] >= np.quantile(sc['B'][m], .95); stabJ[m].append((a & b).sum() / max((a | b).sum(), 1))
    R['stability_rho'] = {m: float(np.nanmean(v)) for m, v in stab.items()}; R['stability_jac'] = {m: float(np.nanmean(v)) for m, v in stabJ.items()}; print(R['stability_rho'], R['stability_jac'])
    # ---- (b3) injection tests (3 seeds)
    # straight grids: other drivers rarely show any lateral acceleration
    gi = d0.grid.map({g: i for i, g in enumerate(gids)}).values; nzr = pd.Series((d0.a_lat_g != 0).values).groupby(gi).mean(); cnt = pd.Series(gi).value_counts()
    straight = np.isin(gi, nzr.index[(nzr < .2) & (cnt.reindex(nzr.index) >= 15)]); R['n_straight_samples'] = int(straight.sum())
    inj = {'contextual (lateral 0.004 g on straight grids)': [], 'global (extra 0.25 g braking)': []}
    for sd_ in range(3):
        r = np.random.default_rng(100 + sd_)
        for name in inj:
            d = d0.copy()
            if name.startswith('contextual'): pick = r.choice(np.where(straight)[0], 100, replace=False); d.loc[pick, 'a_lat_g'] = 0.004 * r.choice([-1, 1], 100)
            else: pick = r.choice(len(d), 100, replace=False); d.loc[pick, 'a_lon_g'] = d.a_lon_g.values[pick] - 0.25
            d = derive(d); y = np.zeros(len(d), int); y[pick] = 1; S2 = all_scores(d, seed=sd_)
            inj[name].append({m: (roc_auc_score(y, S2[m]), np.mean(np.isin(np.argsort(-S2[m])[:int(.05 * len(d))], pick)) * len(d) * .05 / 100) for m in METHODS})
        print('inj seed', sd_, time.time() - t0)
    R['inject'] = {k: {m: dict(auc=float(np.mean([r[m][0] for r in v])), auc_sd=float(np.std([r[m][0] for r in v])), recall5=float(np.mean([r[m][1] for r in v]))) for m in METHODS} for k, v in inj.items()}
    print(json.dumps(R['inject'], indent=1))
    # ---- physical sanity (threshold used for interpretation only; Jansen & Wesseling 2018: 3.0 m/s^2 = 0.306 g)
    hb = (d0.a_lon_g <= -0.306).values; R['harsh_brake_share'] = float(hb.mean()); R['sanity'] = {}
    for m in METHODS:
        t = top[m].values; R['sanity'][m] = dict(precision=float(hb[t].mean()), recall=float(hb[t].sum() / hb.sum()), lift=float(hb[t].mean() / hb.mean()))
    print(pd.DataFrame(R['sanity']).T.round(3))
    # ---- driver rankings
    drv = pd.DataFrame({m: df[m].groupby(d0.drv.values).mean() for m in METHODS}); rk = drv.rank(ascending=False); R['driver_rho'] = drv.corr('spearman').round(3).to_dict()
    top5 = {m: set(rk.index[rk[m] <= 5]) for m in METHODS}; R['top5'] = {m: sorted(map(int, v)) for m, v in top5.items()}; R['top5_overlap_ctx'] = {m: len(top5['Ours'] & top5[m]) for m in METHODS}
    print(rk.T.astype(int).to_string()); print(R['top5']); drv.to_pickle(os.path.join(OUT, 't4_drv.pkl'))
    # ---- cost: single-sample latency
    X, _, _ = feat_matrix(d0, SC); lat = {}; xs = X[:300]
    mdl = {'IForest': IsolationForest(n_estimators=200, random_state=SEED).fit(X), 'OCSVM': OneClassSVM(nu=.05, gamma='scale').fit(X[:2500]), 'LOF': LocalOutlierFactor(n_neighbors=35, novelty=True).fit(X),
           'GMM': GaussianMixture(6, covariance_type='full', reg_covar=1e-3, random_state=SEED).fit(X), 'AutoEnc': MLPRegressor(hidden_layer_sizes=(8, 2, 8), max_iter=150, random_state=SEED).fit(X, X)}
    fn = {'IForest': lambda x: mdl['IForest'].score_samples(x), 'OCSVM': lambda x: mdl['OCSVM'].decision_function(x), 'LOF': lambda x: mdl['LOF'].score_samples(x), 'GMM': lambda x: mdl['GMM'].score_samples(x), 'AutoEnc': lambda x: mdl['AutoEnc'].predict(x)}
    for m, f in fn.items():
        t = time.perf_counter(); [f(xs[i:i + 1]) for i in range(300)]; lat[m] = (time.perf_counter() - t) / 300 * 1e3
    w = np.ones(20); mu, sd = C.base(w); Mrow = C.M; g_ = C.gi
    t = time.perf_counter()
    for i in range(300): z = np.maximum(0, (Mrow[i] - mu[g_[i]]) / sd[g_[i]]); np.sqrt((z * z).sum())
    lat['Ours'] = (time.perf_counter() - t) / 300 * 1e3; R['latency_ms'] = lat; print(lat)
    json.dump(R, open(os.path.join(OUT, 'R4.json'), 'w'), indent=1, default=float); print('done', time.time() - t0)
