import numpy as np, pandas as pd, json, matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy import stats, sparse
from scipy.cluster.hierarchy import linkage, dendrogram, fcluster
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, adjusted_mutual_info_score as ami
from common import *
import warnings; warnings.filterwarnings('ignore')
plt.rcParams.update({'font.size': 7, 'axes.titlesize': 7.5, 'axes.labelsize': 7, 'figure.dpi': 200})
rng = np.random.default_rng(SEED)
d = load(); L = pd.read_pickle(os.path.join(OUT, 'labels.pkl')); d['km'] = L.km.values
names = ['Left turn', 'Accel.', 'Low-speed', 'Right turn', 'High-speed', 'Braking']
gids = np.sort(d.grid.unique()); gmap = {g: i for i, g in enumerate(gids)}; d['gi'] = d.grid.map(gmap); G = len(gids); n = len(d)
d['di'] = d.drv - 1; D = 20; R = {}
# ---- spatial adjacency inferred from consecutive samples
nx = d.groupby('drv')['gi'].shift(-1); ok = d.contig.shift(-1).fillna(False).astype(bool) & nx.notna() & (nx != d.gi)
e = pd.DataFrame({'a': d.gi[ok].astype(int), 'b': nx[ok].astype(int)})
W = np.zeros((G, G)); np.add.at(W, (e.a, e.b), 1); W = W + W.T
R['n_edges'] = int((np.triu(W) > 0).sum()); R['mean_deg'] = float((W > 0).sum(1).mean()); R['iso'] = int(((W > 0).sum(1) == 0).sum())
R['frac_increasing'] = float((e.b > e.a).mean()); np.save(os.path.join(OUT, 'W.npy'), W); np.save(os.path.join(OUT, 'gids.npy'), gids)
print(R)
# ---- (a) driver vs grid
Y = pd.DataFrame({'speed': d.speed, '|a_lon|': d.a_lon_g.abs(), '|a_lat|': d.a_lat_g.abs(), 'a_lon (signed)': d.a_lon_g})
def adj(r2, p): return 1 - (1 - r2) * (n - 1) / (n - p)
Dd = sparse.csr_matrix((np.ones(n), (np.arange(n), d.di)), shape=(n, D)); Gd = sparse.csr_matrix((np.ones(n), (np.arange(n), d.gi)), shape=(n, G))
Xfull = sparse.hstack([Dd, Gd[:, 1:]]).toarray()
rows = []
for c in Y:
    y = Y[c].to_numpy(float); tss = ((y - y.mean()) ** 2).sum()
    mD = pd.Series(y).groupby(d.di.values).transform('mean').to_numpy(); mG = pd.Series(y).groupby(d.gi.values).transform('mean').to_numpy()
    r2d = 1 - ((y - mD) ** 2).sum() / tss; r2g = 1 - ((y - mG) ** 2).sum() / tss
    b = np.linalg.lstsq(Xfull, y, rcond=None)[0]; r2f = 1 - ((y - Xfull @ b) ** 2).sum() / tss
    ad, ag, af = adj(r2d, D), adj(r2g, G), adj(r2f, D + G - 1)
    # permutation test of unique driver effect: permute driver labels within grid
    gy = pd.Series(y).groupby(d.gi.values).transform('mean').to_numpy(); yr = y - gy
    def uniq(dl):
        Dm = np.eye(D)[dl]; Dm = Dm - pd.DataFrame(Dm).groupby(d.gi.values).transform('mean').to_numpy()
        bb = np.linalg.lstsq(Dm, yr, rcond=None)[0]; return ((Dm @ bb) ** 2).sum()
    obs = uniq(d.di.values); null = []
    gi_idx = [np.where(d.gi.values == g)[0] for g in range(G)]
    for _ in range(200):
        pl = d.di.values.copy()
        for ix in gi_idx:
            if len(ix) > 1: pl[ix] = pl[rng.permutation(ix)]
        null.append(uniq(pl))
    p = (1 + sum(x >= obs for x in null)) / 201
    rows.append(dict(feature=c, R2_driver=r2d, adjR2_driver=ad, R2_grid=r2g, adjR2_grid=ag, adjR2_full=af, unique_driver=af - ag, unique_grid=af - ad, p_driver_given_grid=p))
va = pd.DataFrame(rows); print(va.round(3).to_string()); R['var'] = va.round(4).to_dict('records')
# MI with regime membership
R['ami_driver'] = float(ami(d.km, d.di)); R['ami_grid'] = float(ami(d.km, d.gi))
# size-matched control: grids with >=30 samples vs random driver subsets of same size
big = d.groupby('gi').gi.transform('size') >= 30; R['ami_grid_big'] = float(ami(d.km[big], d.gi[big])); R['n_big'] = int(big.sum())
R['ami_driver_big'] = float(ami(d.km[big], d.di[big]))
print({k: R[k] for k in ['ami_driver', 'ami_grid', 'ami_grid_big', 'ami_driver_big', 'n_big']})
# ---- (b) grid types
K = 6; ng = d.groupby('gi').size(); elig = np.where(ng >= 8)[0]; R['n_grids_elig'] = len(elig)
cnt = np.zeros((G, K)); np.add.at(cnt, (d.gi, d.km), 1); glob = cnt.sum(0) / cnt.sum()
kap = 5; prof = (cnt + kap * glob) / (cnt.sum(1, keepdims=True) + kap); H = np.sqrt(prof[elig])
sil = {}
for k in range(2, 8): sil[k] = silhouette_score(H, KMeans(k, n_init=20, random_state=SEED).fit_predict(H))
print('grid sil', {k: round(v, 3) for k, v in sil.items()}); R['grid_sil'] = {k: round(v, 3) for k, v in sil.items()}
kg = 4   # silhouette prefers k=2 (speed split); k=4 reported as interpretable refinement
gt = KMeans(kg, n_init=20, random_state=SEED).fit(H).labels_; R['kg'] = kg
tprof = np.array([prof[elig][gt == t].mean(0) for t in range(kg)]); print(pd.DataFrame(tprof, columns=names).round(2).assign(n=np.bincount(gt)))
Wk = W[np.ix_(elig, elig)]
def assort(lab): iu = np.triu_indices(len(lab), 1); w = Wk[iu]; return (w * (lab[iu[0]] == lab[iu[1]])).sum() / w.sum()
obs = assort(gt); null = np.array([assort(rng.permutation(gt)) for _ in range(2000)]); R['assort'] = dict(obs=float(obs), null=float(null.mean()), p=float((1 + (null >= obs).sum()) / 2001))
def moran(x, Wm):
    P = Wm / np.maximum(Wm.sum(1, keepdims=True), 1); z = x - x.mean(); return (len(x) / P.sum()) * (z @ P @ z) / (z @ z)
gm_ = d.assign(al=d.a_lon_g.abs(), at=d.a_lat_g.abs()).groupby('gi')[['al', 'at', 'speed']].mean().to_numpy()
R['moran'] = {}
for j, nm in enumerate(['|a_lon|', '|a_lat|', 'speed']):
    x = gm_[elig, j]; mo = moran(x, Wk); nl = np.array([moran(rng.permutation(x), Wk) for _ in range(1000)]); R['moran'][nm] = dict(I=float(mo), p=float((1 + (nl >= mo).sum()) / 1001))
print(R['assort'], R['moran'])
pd.to_pickle(dict(elig=elig, gt=gt, tprof=tprof, prof=prof), os.path.join(OUT, 'gridtypes.pkl'))
# ---- (c) driver styles (grid-normalised)
cntD = np.zeros((G, D, K)); np.add.at(cntD, (d.gi, d.di, d.km), 1)
tot = cntD.sum(1); res = np.zeros((D, K))
for dd in range(D):
    m = d.di.values == dd; other = tot - cntD[:, dd, :]
    exp = (other + kap * glob) / (other.sum(1, keepdims=True) + kap)       # leave-driver-out expected share in each grid
    obs_ = np.eye(K)[d.km.values[m]]; res[dd] = (obs_ - exp[d.gi.values[m]]).mean(0)
res_df = pd.DataFrame(res, columns=names, index=np.arange(1, 21)); print(res_df.round(3))
raw = pd.DataFrame(np.array([np.bincount(d.km[d.di == dd], minlength=K) / (d.di == dd).sum() for dd in range(D)]), columns=names, index=np.arange(1, 21))
Z = (res - res.mean(0)) / res.std(0); Lk = linkage(Z, 'ward')
silD = {k: silhouette_score(Z, fcluster(Lk, k, 'maxclust')) for k in [2, 3, 4, 5]}; print('driver sil', silD); R['driver_sil'] = {k: round(v, 3) for k, v in silD.items()}
cl = fcluster(Lk, 3, 'maxclust'); R['driver_clusters3'] = cl.tolist()
turn = res[:, 0] + res[:, 3]; brk = res[:, 5]
R['rho_brake_turn'] = [float(x) for x in stats.spearmanr(brk, turn)]; R['rho_brake_acc'] = [float(x) for x in stats.spearmanr(brk, res[:, 1])]
R['rho_raw_brake_turn'] = [float(x) for x in stats.spearmanr(raw['Braking'], raw['Left turn'] + raw['Right turn'])]
print(R['rho_brake_turn'], R['rho_brake_acc'], R['rho_raw_brake_turn'])
# ---- (d) early vs late (grid-adjusted)
Yd = pd.DataFrame({'|a_lon|': d.a_lon_g.abs(), '|a_lat|': d.a_lat_g.abs(), 'speed': d.speed}); out = []; delta = {}
for c in Yd:
    y = Yd[c].to_numpy(float); S = np.zeros((G, D)); N = np.zeros((G, D)); np.add.at(S, (d.gi, d.di), y); np.add.at(N, (d.gi, d.di), 1)
    gm0 = y.mean(); rs = np.zeros(n)
    for dd in range(D):
        m = np.where(d.di.values == dd)[0]; so = S.sum(1) - S[:, dd]; no = N.sum(1) - N[:, dd]; mu = (so + 5 * gm0) / (no + 5); rs[m] = y[m] - mu[d.gi.values[m]]
    early = np.array([rs[(d.di.values == dd) & (d.frac.values < .5)].mean() for dd in range(D)]); late = np.array([rs[(d.di.values == dd) & (d.frac.values >= .5)].mean() for dd in range(D)])
    w = stats.wilcoxon(late - early); delta[c] = late - early
    out.append(dict(feature=c, early=early.mean(), late=late.mean(), mean_diff=(late - early).mean(), p_wilcoxon=w.pvalue, n_up=int(((late - early) > 0).sum())))
    rs_ = rs
ed = pd.DataFrame(out); print(ed.round(4).to_string()); R['early_late'] = ed.round(5).to_dict('records')
json.dump(R, open(os.path.join(OUT, 'R2.json'), 'w'), indent=1, default=float)
# ---- figure 2
fig, ax = plt.subplots(1, 4, figsize=(7.2, 2.0), gridspec_kw=dict(width_ratios=[1.15, 1.1, 1.0, 0.8]))
x = np.arange(len(va)); w = .27
ax[0].bar(x - w, va.adjR2_driver, w, label='driver only'); ax[0].bar(x, va.adjR2_grid, w, label='grid only'); ax[0].bar(x + w, va.unique_driver.clip(lower=0), w, label='driver | grid')
ax[0].set_xticks(x); ax[0].set_xticklabels(['speed', '|a_lon|', '|a_lat|', 'a_lon'], fontsize=6); ax[0].set_ylabel('adjusted R$^2$'); ax[0].legend(fontsize=5, frameon=False); ax[0].set_title('(a) who vs where')
im = ax[1].imshow(tprof, cmap='viridis', aspect='auto'); ax[1].set_xticks(range(K)); ax[1].set_xticklabels(names, rotation=60, fontsize=5.5)
ax[1].set_yticks(range(kg)); ax[1].set_yticklabels([f'T{t+1} (n={c})' for t, c in enumerate(np.bincount(gt))], fontsize=5.5); ax[1].set_title('(b) grid types: regime share')
for i in range(kg):
    for j in range(K): ax[1].text(j, i, f'{tprof[i,j]:.2f}', ha='center', va='center', fontsize=4.5, color='w' if tprof[i, j] < tprof.max() * .6 else 'k')
dendrogram(Lk, labels=np.arange(1, 21), ax=ax[2], leaf_font_size=5.5, color_threshold=Lk[-1, 2] * 0.999, above_threshold_color='gray'); ax[2].set_title('(c) driver styles (Ward)'); ax[2].tick_params(axis='y', labelsize=5)
for c, mk in zip(['|a_lon|', '|a_lat|'], ['o', 's']): ax[3].scatter(np.arange(1, 21), delta[c] / Yd[c].std(), s=6, marker=mk, label=c)
ax[3].axhline(0, color='k', lw=.5); ax[3].set_xlabel('driver'); ax[3].set_ylabel('late $-$ early (SD units)'); ax[3].legend(fontsize=5, frameon=False); ax[3].set_title('(d) within-drive')
plt.tight_layout(); plt.savefig(os.path.join(OUT, 'fig2.pdf'), bbox_inches='tight'); plt.savefig(os.path.join(OUT, 'fig2.png'), bbox_inches='tight')
