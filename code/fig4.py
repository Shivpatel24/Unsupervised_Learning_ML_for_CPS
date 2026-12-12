import numpy as np, pandas as pd, json, matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from common import *
plt.rcParams.update({'font.size': 7, 'axes.titlesize': 7.5, 'axes.labelsize': 7, 'figure.dpi': 200})
R = json.load(open(os.path.join(OUT, 'R4.json'))); M = ['Ours', 'Ours-noctx', 'IForest', 'OCSVM', 'LOF', 'GMM', 'AutoEnc']
sp = pd.DataFrame(R['spearman']).loc[M, M].values; jc = pd.DataFrame(R['jaccard']).loc[M, M].values
mat = np.where(np.tril(np.ones((7, 7))) > 0, sp, jc)
d = pd.read_pickle(os.path.join(OUT, 'scored.pkl')); S = pd.read_pickle(os.path.join(OUT, 't4_scores.pkl'))
fig, ax = plt.subplots(1, 4, figsize=(7.2, 2.15), gridspec_kw=dict(width_ratios=[1.35, 1, 1, 1]))
ax[0].imshow(mat, cmap='Blues', vmin=0, vmax=1); ax[0].set_xticks(range(7)); ax[0].set_yticks(range(7)); lab = ['Ours', 'Ours-nc', 'IF', 'OCSVM', 'LOF', 'GMM', 'AE']
ax[0].set_xticklabels(lab, rotation=60, fontsize=5.5); ax[0].set_yticklabels(lab, fontsize=5.5); ax[0].set_title('(a) $\\rho$ (lower), Jaccard (upper)')
for i in range(7):
    for j in range(7):
        if i != j: ax[0].text(j, i, f'{mat[i,j]:.2f}', ha='center', va='center', fontsize=4.8, color='w' if mat[i, j] > .6 else 'k')
inj = R['inject']; ks = list(inj); x = np.arange(7); w = .38
for q, (k, c) in enumerate(zip(ks, ['C0', 'C1'])): ax[1].bar(x + (q - .5) * w, [inj[k][m]['auc'] for m in M], w, yerr=[inj[k][m]['auc_sd'] for m in M], color=c, error_kw=dict(lw=.5), label=['contextual', 'global'][q])
ax[1].axhline(.5, color='gray', lw=.5, ls='--'); ax[1].set_xticks(x); ax[1].set_xticklabels(lab, rotation=60, fontsize=5.5); ax[1].set_ylim(.4, 1); ax[1].set_ylabel('AUC (injected anomalies)'); ax[1].legend(fontsize=5, frameon=False, loc='upper right'); ax[1].set_title('(b) injection test')
P = S.rank(pct=True)
def case(a, drv, pos, title):
    s = d[(d.drv == drv) & (d.pos.between(pos - 14, pos + 14))]; t = s.pos - pos
    a.plot(t, s.a_lon_g, '-', lw=.8, label='$a_{lon}$'); a.plot(t, 10 * s.a_lat_g, '-', lw=.8, label='10$\\,a_{lat}$'); a.axvline(0, color='r', lw=.6, ls='--')
    a2 = a.twinx(); a2.plot(t, s.speed, ':', color='gray', lw=.8); a2.set_ylabel('speed (km/h)', fontsize=6, color='gray'); a2.tick_params(labelsize=5.5)
    row = d[(d.drv == drv) & (d.pos == pos)].index[0]; a.set_title(title + f'\nours {100*P.Ours[row]:.0f}th pct, IF {100*P.IForest[row]:.0f}th pct, grid {int(d.grid[row])}', fontsize=6); a.set_xlabel('seconds'); a.set_ylabel('g'); a.legend(fontsize=5, frameon=False, loc='upper left')
case(ax[2], 10, 698, '(c) only ours flags'); case(ax[3], 11, 103, '(d) only IF flags')
plt.tight_layout(); plt.savefig(os.path.join(OUT, 'fig4.pdf'), bbox_inches='tight'); plt.savefig(os.path.join(OUT, 'fig4.png'), bbox_inches='tight')
