"""Context-aware driving score (Task 3), reusable for Task 4 (held-out and injected data)."""
import numpy as np
KAP, KG, FLOOR = 5.0, 5.0, 0.3
class Ctx:
    def __init__(s, d, W, gids):
        s.G, s.D = len(gids), 20; s.gi = d.grid.map({g: i for i, g in enumerate(gids)}).values; s.di = d.drv.values - 1
        s.M = np.sqrt(np.c_[d.a_lon_neg_g, d.a_lon_pos_g, d.a_lat_g.abs()])
        s.S1 = np.zeros((s.G, s.D, 3)); s.S2 = np.zeros((s.G, s.D, 3)); s.N = np.zeros((s.G, s.D))
        np.add.at(s.S1, (s.gi, s.di), s.M); np.add.at(s.S2, (s.gi, s.di), s.M ** 2); np.add.at(s.N, (s.gi, s.di), 1); s.A = (W > 0).astype(float)
    def base(s, w, kap=KAP, nbr=True, ctx=True):
        T1 = np.einsum('d,gdj->gj', w, s.S1); T2 = np.einsum('d,gdj->gj', w, s.S2); Nn = s.N @ w
        gm = T1.sum(0) / Nn.sum(); gE = T2.sum(0) / Nn.sum(); gs = np.sqrt(gE - gm ** 2)
        if not ctx: return np.tile(gm, (s.G, 1)), np.tile(gs, (s.G, 1))
        P1, P2, PN = (s.A @ T1, s.A @ T2, s.A @ Nn) if nbr else (0 * T1, 0 * T2, 0 * Nn)
        pm = (P1 + KG * gm) / (PN[:, None] + KG); pE = (P2 + KG * gE) / (PN[:, None] + KG)
        mu = (T1 + kap * pm) / (Nn[:, None] + kap); E2 = (T2 + kap * pE) / (Nn[:, None] + kap)
        return mu, np.sqrt(np.maximum(E2 - mu ** 2, (FLOOR * gs) ** 2))
    def score(s, idx, mu, sd):
        z = np.maximum(0, (s.M[idx] - mu[s.gi[idx]]) / sd[s.gi[idx]]); return np.sqrt((z ** 2).sum(1))
    def fit_score(s, train_drivers, idx, **kw):
        w = np.zeros(s.D); w[list(train_drivers)] = 1; mu, sd = s.base(w, **kw); return s.score(idx, mu, sd)
    def lodo(s, **kw):
        out = np.zeros(len(s.gi))
        for k in range(s.D): ix = np.where(s.di == k)[0]; out[ix] = s.fit_score([j for j in range(s.D) if j != k], ix, **kw)
        return out
