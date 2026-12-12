import numpy as np, pandas as pd, matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE, trustworthiness
from common import *
import warnings; warnings.filterwarnings('ignore')
plt.rcParams.update({'font.size': 7, 'axes.titlesize': 7.5, 'axes.labelsize': 7, 'figure.dpi': 200})
d = load(); L = pd.read_pickle(os.path.join(OUT, 'labels.pkl')); d['km'] = L.km.values
X, sc, cols = feat_matrix(d); pca = PCA().fit(X); P = pca.transform(X)
print('PCA var', pca.explained_variance_ratio_.round(3)); print(pd.DataFrame(pca.components_[:4], columns=cols).round(2))
names = {0: 'Left turn', 1: 'Accelerating', 2: 'Low-speed cruise/idle', 3: 'Right turn', 4: 'High-speed cruise', 5: 'Braking'}
cm = plt.get_cmap('tab10'); rng = np.random.default_rng(SEED); sub = rng.choice(len(d), 4000, replace=False)
fig, ax = plt.subplots(1, 4, figsize=(7.2, 1.9))
for k in range(6): m = d.km.values == k; ax[0].scatter(P[m, 0][::4], P[m, 1][::4], s=1, color=cm(k), label=names[k])
ax[0].set_xlabel(f'PC1 ({pca.explained_variance_ratio_[0]*100:.0f}%)'); ax[0].set_ylabel(f'PC2 ({pca.explained_variance_ratio_[1]*100:.0f}%)'); ax[0].set_title('(a) PCA')
tw = {}
for i, p in enumerate([10, 150]):
    e = TSNE(2, perplexity=p, random_state=SEED, init='pca').fit_transform(X[sub]); tw[p] = trustworthiness(X[sub], e, n_neighbors=15)
    for k in range(6): m = d.km.values[sub] == k; ax[1 + i].scatter(e[m, 0], e[m, 1], s=1, color=cm(k))
    ax[1 + i].set_title(f'({"bc"[i]}) t-SNE, perplexity {p}'); ax[1 + i].set_xticks([]); ax[1 + i].set_yticks([])
print('trust', tw, 'pca2', trustworthiness(X[sub], P[sub, :2], n_neighbors=15))
sel = pd.read_pickle(os.path.join(OUT, 't1_sel.pkl'))['sel']
a = ax[3]; a.plot(sel.k, sel.km_sil, 'o-', ms=3, label='k-means sil.'); a.plot(sel.k, sel.ag_sil, 's-', ms=3, label='Ward sil.')
a.set_xlabel('k'); a.set_ylabel('silhouette'); a.set_title('(d) choosing k'); a2 = a.twinx(); a2.plot(sel.k, sel.km_db, '^--', ms=3, color='C3', label='k-means DB'); a2.set_ylabel('Davies-Bouldin')
h1, l1 = a.get_legend_handles_labels(); h2, l2 = a2.get_legend_handles_labels(); a.legend(h1 + h2, l1 + l2, fontsize=5, loc='upper right', frameon=False)
h, l = ax[0].get_legend_handles_labels(); fig.legend(h, l, ncol=6, loc='lower center', fontsize=6, frameon=False, markerscale=4, bbox_to_anchor=(0.45, -0.07))
plt.tight_layout(); plt.savefig(os.path.join(OUT, 'fig1.pdf'), bbox_inches='tight'); plt.savefig(os.path.join(OUT, 'fig1.png'), bbox_inches='tight')
