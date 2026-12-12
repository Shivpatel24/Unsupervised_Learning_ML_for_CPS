import numpy as np, pandas as pd, json, matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from common import *
plt.rcParams.update({'font.size': 7, 'axes.titlesize': 7.5, 'axes.labelsize': 7, 'figure.dpi': 200})
drv = pd.read_pickle(os.path.join(OUT, 'drv.pkl')).sort_values('score'); gr = pd.read_pickle(os.path.join(OUT, 'gr.pkl')); R = json.load(open(os.path.join(OUT, 'R3.json')))
fig, ax = plt.subplots(1, 4, figsize=(7.2, 2.1), gridspec_kw=dict(width_ratios=[1, 1.25, 1, 1]))
y = np.arange(20); ax[0].errorbar(drv.score, y, xerr=[drv.score - drv.lo, drv.hi - drv.score], fmt='o', ms=2.5, lw=.8, capsize=1.5)
ax[0].set_yticks(y); ax[0].set_yticklabels(drv.driver.astype(int), fontsize=5.5); ax[0].set_xlabel('driver score (100 = gentle)'); ax[0].set_ylabel('driver (harshest at bottom)'); ax[0].set_title('(a) scores, 90% CI')
cols = ['#4c72b0', '#55a868', '#c44e52', '#8172b2']; tn = ['T1 crawl', 'T2 free-flow', 'T3 turn zones', 'T4 stop-go']
for t in range(4):
    m = gr.type == t; ax[1].scatter(gr.grid[m], gr.risk[m], s=3, color=cols[t], label=tn[t], alpha=.7)
c = gr[gr.consistent]; ax[1].scatter(c.grid, c.risk, s=9, facecolors='none', edgecolors='k', lw=.4, label='consistent'); ax[1].axhline(R['gm_e'], color='gray', lw=.5, ls='--')
ax[1].set_ylim(0, 4.0); ax[1].set_xlabel('grid id (route order)'); ax[1].set_ylabel('grid risk (shrunk)'); ax[1].set_title('(b) grid risk'); ax[1].legend(fontsize=4.5, frameon=False, ncol=2, loc='upper left')
lab = ['<5', '5-14', '15-39', '40+']; F = R['flag_rate_by_support']; xs = np.arange(4)
for k, nm, st in [('ours', 'ours (pooled prior)', '-o'), ('nonbr', 'shrink to global', '--s'), ('k0', 'no shrinkage', ':^'), ('glob', 'no context', '-.x')]: ax[2].plot(xs, [100 * F[k][v] for v in lab], st, ms=3, lw=.8, label=nm)
ax[2].axhline(2.5, color='gray', lw=.5); ax[2].set_xticks(xs); ax[2].set_xticklabels(lab); ax[2].set_xlabel('other-driver samples in grid'); ax[2].set_ylabel('% flagged (nominal 2.5)'); ax[2].set_title('(c) sparse grids'); ax[2].legend(fontsize=4.5, frameon=False)
sc = pd.read_pickle(os.path.join(OUT, 'scored.pkl')); f = sc[sc.flag]; cb = pd.cut(f.n_other, [0, 5, 15, 40, 1e9], right=False, labels=lab)
bp = [f.conf[cb == v].values for v in lab]; ax[3].boxplot(bp, tick_labels=lab, widths=.5, flierprops=dict(markersize=1.5), medianprops=dict(color='C3')); ax[3].set_xlabel('other-driver samples in grid'); ax[3].set_ylabel('confidence of flag'); ax[3].set_title('(d) instance confidence')
plt.tight_layout(); plt.savefig(os.path.join(OUT, 'fig3.pdf'), bbox_inches='tight'); plt.savefig(os.path.join(OUT, 'fig3.png'), bbox_inches='tight')
