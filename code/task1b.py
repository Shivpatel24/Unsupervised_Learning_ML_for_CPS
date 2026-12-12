import numpy as np, pandas as pd, json, matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.cluster import KMeans, AgglomerativeClustering, HDBSCAN
from sklearn.mixture import GaussianMixture
from sklearn.metrics import adjusted_rand_score as ari
from common import *
import warnings; warnings.filterwarnings('ignore')
d = load(); X, sc, cols = feat_matrix(d); K = 6
km = KMeans(K, n_init=20, random_state=SEED).fit(X)
gm = GaussianMixture(K, covariance_type='full', n_init=5, random_state=SEED).fit(X)
hd = HDBSCAN(min_cluster_size=120, min_samples=10, copy=True).fit(X)
rng = np.random.default_rng(SEED); ss = rng.choice(len(d), 6000, replace=False)
ag = AgglomerativeClustering(K, linkage='ward').fit(X[ss]).labels_
d['km'] = km.labels_; d['gm'] = gm.predict(X); d['hdb'] = hd.labels_
from sklearn.neighbors import KNeighborsClassifier
agf = KNeighborsClassifier(5).fit(X[ss], ag).predict(X); d['ag'] = agf
print('ARI km-gm', ari(d.km, d.gm), 'km-ag', ari(d.km, d.ag), 'km-hdb', ari(d.km[d.hdb >= 0], d.hdb[d.hdb >= 0]))
prof = d.groupby('km').agg(n=('km', 'size'), speed=('speed', 'mean'), a_lon=('a_lon_g', 'mean'), a_lat_abs=('a_lat_g', lambda s: s.abs().mean()),
        lat_zero=('a_lat_g', lambda s: (s == 0).mean()), j_lon=('j_lon', lambda s: s.abs().mean()), lon_p95=('a_lon_g', lambda s: s.quantile(.95)), lon_p05=('a_lon_g', lambda s: s.quantile(.05)),
        lon_min=('a_lon_g', 'min'), lon_max=('a_lon_g', 'max'))
prof['share'] = prof.n / len(d); print(prof.round(3).to_string())
print(d.groupby('km').a_lat_g.agg(['mean', 'min', 'max']).round(3))
d[['drv', 't', 'grid', 'km', 'gm', 'hdb', 'ag']].to_pickle(os.path.join(OUT, 'labels.pkl'))
print('GM profile'); print(d.groupby('gm').agg(n=('gm', 'size'), speed=('speed', 'mean'), a_lon=('a_lon_g', 'mean'), lat=('a_lat_g', lambda s: s.abs().mean())).round(3))
print('HDB'); print(d.groupby('hdb').agg(n=('hdb', 'size'), speed=('speed', 'mean'), a_lon=('a_lon_g', 'mean'), lat=('a_lat_g', lambda s: s.abs().mean())).round(3))
