import numpy as np, pandas as pd, json
from scipy import stats
from common import *
rng = np.random.default_rng(SEED)
d = load(); W = np.load(os.path.join(OUT, 'W.npy')); gids = np.load(os.path.join(OUT, 'gids.npy'))
gmap = {g: i for i, g in enumerate(gids)}; d['gi'] = d.grid.map(gmap); d['di'] = d.drv - 1; G, D, n = len(gids), 20, len(d)
M = np.sqrt(np.c_[d.a_lon_neg_g, d.a_lon_pos_g, d.a_lat_g.abs()])        # sqrt-magnitudes: braking, acceleration, |lateral|
gi, di = d.gi.values, d.di.values
S1 = np.zeros((G, D, 3)); S2 = np.zeros((G, D, 3)); N = np.zeros((G, D))
np.add.at(S1, (gi, di), M); np.add.at(S2, (gi, di), M ** 2); np.add.at(N, (gi, di), 1)
A = (W > 0).astype(float); KAP, KG, FLOOR = 5.0, 5.0, 0.3
def base(w, kap=KAP, nbr=True, ctx=True):
    T1 = np.einsum('d,gdj->gj', w, S1); T2 = np.einsum('d,gdj->gj', w, S2); Nn = N @ w
    gm = T1.sum(0) / Nn.sum(); gE = T2.sum(0) / Nn.sum(); gs = np.sqrt(gE - gm ** 2)
    if not ctx: return np.tile(gm, (G, 1)), np.tile(gs, (G, 1)), Nn
    P1, P2, PN = (A @ T1, A @ T2, A @ Nn) if nbr else (0 * T1, 0 * T2, 0 * Nn)
    pm = (P1 + KG * gm) / (PN[:, None] + KG); pE = (P2 + KG * gE) / (PN[:, None] + KG)
    if kap == 0:
        mu = np.where(Nn[:, None] > 0, T1 / np.maximum(Nn[:, None], 1), pm); E2 = np.where(Nn[:, None] > 0, T2 / np.maximum(Nn[:, None], 1), pE)
    else:
        mu = (T1 + kap * pm) / (Nn[:, None] + kap); E2 = (T2 + kap * pE) / (Nn[:, None] + kap)
    sd = np.sqrt(np.maximum(E2 - mu ** 2, (FLOOR * gs) ** 2)); return mu, sd, Nn
def score(idx, mu, sd): z = np.maximum(0, (M[idx] - mu[gi[idx]]) / sd[gi[idx]]); return np.sqrt((z ** 2).sum(1))
idx_d = [np.where(di == k)[0] for k in range(D)]
def lodo(**kw):
    s = np.zeros(n); no = np.zeros(n)
    for k in range(D):
        w = np.ones(D); w[k] = 0; mu, sd, Nn = base(w, **kw); s[idx_d[k]] = score(idx_d[k], mu, sd); no[idx_d[k]] = Nn[gi[idx_d[k]]]
    return s, no
s, n_other = lodo(); s_glob, _ = lodo(ctx=False); s_nonbr, _ = lodo(nbr=False); s_k0, _ = lodo(kap=0)
tau = np.quantile(s, .975); R = {'tau': float(tau), 'prop_zero': float((s == 0).mean())}
# ---- bootstrap refits: baselines from bootstrap of the OTHER drivers; block-bootstrap of the driver's own seconds
B = 300; BL = 30; flagc = np.zeros(n); Hb = np.zeros((B, D)); Fb = np.zeros((B, D))
blocks = [(d.pos.values[ix] // BL).astype(int) for ix in idx_d]
for b in range(B):
    for k in range(D):
        oth = np.delete(np.arange(D), k); w = np.zeros(D); w[:] = np.bincount(rng.choice(oth, D - 1), minlength=D); w[k] = 0
        mu, sd, _ = base(w); sb = score(idx_d[k], mu, sd); flagc[idx_d[k]] += (sb >= tau)
        bl = blocks[k]; nb = bl.max() + 1; bs = np.bincount(bl, sb, nb); bn = np.bincount(bl, minlength=nb); pick = rng.integers(0, nb, nb)
        Hb[b, k] = bs[pick].sum() / bn[pick].sum(); Fb[b, k] = np.bincount(bl, (sb >= tau).astype(float), nb)[pick].sum() / bn[pick].sum()
p = flagc / B; conf = np.maximum(p, 1 - p); flag = s >= tau
R['flagged'] = int(flag.sum()); R['conf_flagged_mean'] = float(conf[flag].mean()); R['conf_flagged_ge80'] = float((conf[flag] >= .8).mean()); R['conf_unflagged_mean'] = float(conf[~flag].mean())
bins = [0, 5, 15, 40, 1e9]; lab = ['<5', '5-14', '15-39', '40+']; cb = np.asarray(pd.cut(n_other, bins, labels=lab, right=False).astype(str))
R['conf_by_support'] = pd.Series(conf[flag]).groupby(cb[flag]).mean().round(3).to_dict()
R['flag_rate_by_support'] = {k: {v: float(np.mean((sv >= np.quantile(sv, .975))[cb == v])) for v in lab} for k, sv in dict(ours=s, nonbr=s_nonbr, k0=s_k0, glob=s_glob).items()}
print(R['flag_rate_by_support'])
# ---- driver scores
h = np.array([s[ix].mean() for ix in idx_d]); med = np.median(h); score100 = 100 * 2 ** (-h / med)
Sb = 100 * 2 ** (-Hb / med)
lo, hi = np.percentile(Sb, 5, 0), np.percentile(Sb, 95, 0)
rank_b = stats.rankdata(-Hb, axis=1); rk_lo, rk_hi = np.percentile(rank_b, 5, 0), np.percentile(rank_b, 95, 0)   # rank 1 = harshest
drv = pd.DataFrame(dict(driver=np.arange(1, 21), n=[len(i) for i in idx_d], h=h, score=score100, lo=lo, hi=hi, rank=stats.rankdata(-h), rank_lo=rk_lo, rank_hi=rk_hi, flag_rate=[flag[i].mean() for i in idx_d],
                        h_glob=[s_glob[i].mean() for i in idx_d]))
print(drv.round(2).to_string())
P = np.array([[np.mean(Hb[:, i] > Hb[:, j]) for j in range(D)] for i in range(D)])   # P(i harsher than j)
sep = np.triu((P > .95) | (P < .05), 1).sum(); R['pairs_sep95'] = int(sep); R['pairs'] = 190
order = np.argsort(-h); R['order_harshest_first'] = (order + 1).tolist()
# ---- aggregation property tests
R['rho_h_n'] = [float(x) for x in stats.spearmanr(h, drv.n)]
rhos = []
for r in range(100):
    hh = []
    for ix, bl in zip(idx_d, blocks):
        nb = bl.max() + 1; keep = rng.permutation(nb)[: nb // 2]; m = np.isin(bl, keep); hh.append(s[ix][m].mean())
    rhos.append(stats.spearmanr(h, hh)[0])
R['half_drive_rho'] = float(np.mean(rhos))
# grid difficulty: global-baseline exceedance
mu_g, sd_g, _ = base(np.ones(D), ctx=False); e = score(np.arange(n), mu_g, sd_g)
Ng = np.bincount(gi, minlength=G); Rg_raw = np.bincount(gi, e, G) / np.maximum(Ng, 1)
nb_mean = (A @ (Rg_raw * Ng)) / np.maximum(A @ Ng, 1); gm_e = e.mean()
Rg = (Ng * Rg_raw + 5 * np.where(A @ Ng > 0, nb_mean, gm_e)) / (Ng + 5)
expo = np.array([Rg[gi[ix]].mean() for ix in idx_d]); R['rho_ctx_vs_exposure'] = [float(x) for x in stats.spearmanr(h, expo)]
R['rho_glob_vs_exposure'] = [float(x) for x in stats.spearmanr(drv.h_glob, expo)]
easy = Rg < np.median(Rg[Ng > 0]); R['easy_hard_rho'] = float(stats.spearmanr([s[ix][easy[gi[ix]]].mean() for ix in idx_d], [s[ix][~easy[gi[ix]]].mean() for ix in idx_d])[0])
R['rho_ctx_vs_glob'] = float(stats.spearmanr(h, drv.h_glob)[0])
# ---- grid risk with driver-level bootstrap CI
nd = (N > 0).sum(1); rows = []
for g in range(G):
    if nd[g] < 3: continue
    ds = np.where(N[g] > 0)[0]; per = np.array([e[(gi == g) & (di == k)].mean() for k in ds]); bs_ = [per[rng.integers(0, len(per), len(per))].mean() for _ in range(500)]
    rows.append(dict(grid=gids[g], gi=g, n=int(Ng[g]), n_drv=int(nd[g]), risk=Rg[g], raw=per.mean(), lo=np.percentile(bs_, 5), frac_hi=float(np.mean(per > np.quantile(e, .9))), flagrate_ctx=float(flag[gi == g].mean())))
gr = pd.DataFrame(rows); gr['consistent'] = gr.lo > gm_e * 1.0
print(gr.sort_values('lo', ascending=False).head(12).round(3).to_string()); R['n_consistent'] = int(gr.consistent.sum()); R['n_grid_eval'] = len(gr); R['gm_e'] = float(gm_e)
gt = pd.read_pickle(os.path.join(OUT, 'gridtypes.pkl')); tmap = dict(zip(gt['elig'], gt['gt']))
gr['type'] = gr.gi.map(tmap); print(gr[gr.consistent].groupby('type').size(), gr.groupby('type').size())
d['s'] = s; d['s_glob'] = s_glob; d['s_nonbr'] = s_nonbr; d['s_k0'] = s_k0; d['flag'] = flag; d['conf'] = conf; d['n_other'] = n_other; d['e'] = e
d.to_pickle(os.path.join(OUT, 'scored.pkl')); drv.to_pickle(os.path.join(OUT, 'drv.pkl')); gr.to_pickle(os.path.join(OUT, 'gr.pkl')); np.save(os.path.join(OUT, 'Hb.npy'), Hb); np.save(os.path.join(OUT, 'Rg.npy'), Rg)
json.dump(R, open(os.path.join(OUT, 'R3.json'), 'w'), indent=1, default=float); print({k: v for k, v in R.items() if k != 'flag_rate_by_support'})
