import numpy as np, pandas as pd, json
from common import *
drv = pd.read_pickle(os.path.join(OUT, 'drv.pkl')); drv.round(4).to_csv(os.path.join(OUT, 'driver_scores.csv'), index=False)
gr = pd.read_pickle(os.path.join(OUT, 'gr.pkl')); gr.round(4).to_csv(os.path.join(OUT, 'grid_risk.csv'), index=False)
W = np.load(os.path.join(OUT, 'W.npy')); g = np.load(os.path.join(OUT, 'gids.npy')); i, j = np.where(np.triu(W) > 0)
pd.DataFrame({'grid_a': g[i], 'grid_b': g[j], 'transitions': W[i, j].astype(int)}).to_csv(os.path.join(OUT, 'grid_adjacency_edges.csv'), index=False)
