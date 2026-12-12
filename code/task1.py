import numpy as np, pandas as pd, json, matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE, trustworthiness
from sklearn.cluster import KMeans, AgglomerativeClustering, HDBSCAN
from sklearn.mixture import GaussianMixture
from sklearn.metrics import silhouette_score, davies_bouldin_score, adjusted_rand_score
from sklearn.neighbors import kneighbors_graph
from common import *
rng = np.random.default_rng(SEED)
d = load(); X, sc, cols = feat_matrix(d); R = {}
R['n'] = len(d); R['zero_lat'] = float((d.a_lat_g == 0).mean()); R['stop'] = float(d.stop.mean())
R['spearman_speed_lon'] = float(d[['speed', 'a_lon_g']].corr('spearman').iloc[0, 1])
# ---- (b) PCA
pca = PCA().fit(X); R['pca_var'] = pca.explained_variance_ratio_.round(3).tolist()
R['pca_load'] = pd.DataFrame(pca.components_[:3], columns=cols).round(2).to_dict('records')
P = pca.transform(X)
# t-SNE on a 4000 subsample, perplexity sweep
sub = rng.choice(len(d), 4000, replace=False)
emb = {}; tw = {}
for p in [10, 40, 150]:
    e = TSNE(2, perplexity=p, random_state=SEED, init='pca').fit_transform(X[sub]); emb[p] = e
    tw[p] = float(trustworthiness(X[sub], e, n_neighbors=15))
tw['pca2'] = float(trustworthiness(X[sub], P[sub, :2], n_neighbors=15)); R['trust'] = tw
# ---- (c) clustering model selection
Ks = range(2, 9); ss = rng.choice(len(d), 5000, replace=False); sel = []
for k in Ks:
    km = KMeans(k, n_init=10, random_state=SEED).fit(X)
    gm = GaussianMixture(k, covariance_type='full', n_init=3, random_state=SEED).fit(X)
    gl = gm.predict(X)
    ag = AgglomerativeClustering(k, linkage='ward').fit_predict(X[ss])
    sel.append(dict(k=k, km_sil=silhouette_score(X, km.labels_, sample_size=5000, random_state=SEED), km_db=davies_bouldin_score(X, km.labels_),
                    gm_bic=gm.bic(X), gm_sil=silhouette_score(X, gl, sample_size=5000, random_state=SEED), gm_db=davies_bouldin_score(X, gl),
                    ag_sil=silhouette_score(X[ss], ag), ag_db=davies_bouldin_score(X[ss], ag)))
sel = pd.DataFrame(sel); print(sel.round(3)); R['sel'] = sel.round(3).to_dict('records')
hd = {}
for mcs in [30, 60, 120]:
    h = HDBSCAN(min_cluster_size=mcs, min_samples=10).fit(X); l = h.labels_
    m = l >= 0; hd[mcs] = dict(k=int(l.max() + 1), noise=float((~m).mean()), sil=float(silhouette_score(X[m], l[m], sample_size=5000, random_state=SEED)) if l.max() >= 1 else None)
print(hd); R['hdb'] = hd
pd.to_pickle(dict(sel=sel, hd=hd), os.path.join(OUT, 't1_sel.pkl'))
K = int(os.environ.get('K', 0)) or int(sel.loc[sel.gm_bic.idxmin(), 'k'])
print('K from BIC', K, ' best silhouette k', sel.loc[sel.km_sil.idxmax(), 'k'])
