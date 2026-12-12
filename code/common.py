import numpy as np, pandas as pd, os
SEED = 0
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, '..', 'out'); os.makedirs(OUT, exist_ok=True)
DATA = os.environ.get('DATA_XLSX', os.path.join(HERE, 'PROJECT_2_DATASET_FINAL.xlsx'))

def load():
    pk = os.path.join(OUT, 'raw.pkl')
    if os.path.exists(pk): d = pd.read_pickle(pk)
    else:
        d = pd.read_excel(DATA); d.to_pickle(pk)
    d = d.rename(columns={'UNIX TIMESTAMP': 't', 'driver_id_new': 'drv', 'grid_no': 'grid'})
    d = d.sort_values(['drv', 't']).reset_index(drop=True)
    g = d.groupby('drv')
    dt = g['t'].diff()
    d['contig'] = (dt == 1)
    for c in ['a_lon_g', 'a_lat_g']:
        dd = g[c].diff()
        d['j_' + c[2:5]] = np.where(d['contig'], dd, 0.0)   # jerk (g/s), 0 across time gaps
    d['pos'] = g.cumcount(); d['frac'] = d['pos'] / g['t'].transform('count')   # relative time in drive
    d['stop'] = (d.speed == 0).astype(int)
    return d

def feat_matrix(d, scales=None):
    """Context-free feature matrix for Tasks 1 and 4: asinh-compressed, standardised."""
    cols = ['speed', 'a_lon_g', 'a_lat_g', 'j_lon', 'j_lat']
    X = d[cols].to_numpy(float)
    if scales is None:
        s = np.array([np.median(np.abs(X[:, j][X[:, j] != 0])) for j in range(X.shape[1])])
        s[0] = 1.0
        Z = np.arcsinh(X / s); Z[:, 0] = X[:, 0]
        scales = dict(s=s, mu=Z.mean(0), sd=Z.std(0))
    Z = np.arcsinh(X / scales['s']); Z[:, 0] = X[:, 0]
    return (Z - scales['mu']) / scales['sd'], scales, cols
