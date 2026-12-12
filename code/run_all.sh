#!/bin/bash
# Reproduces every number and figure. Needs PROJECT_2_DATASET_FINAL.xlsx in this folder (or set DATA_XLSX).
# Python 3.13, numpy, pandas, scipy, scikit-learn>=1.3, matplotlib, openpyxl. Seed = 0 everywhere (common.py: SEED).
set -e
python3 task1.py        # model selection for Task 1 (k, silhouette, DB, BIC, HDBSCAN)      -> out/t1_sel.pkl
python3 task1b.py       # final clusterings + regime profiles (Table 1)                      -> out/labels.pkl
python3 task1fig.py     # Figure 1 (PCA, t-SNE, choice of k)                                 -> out/fig1.pdf
python3 task2.py        # Task 2: variance decomposition, grid graph/types, drivers, within-drive; Figure 2 -> out/R2.json, out/fig2.pdf
python3 task3.py        # Task 3: score, shrinkage, bootstrap confidence, driver/grid scores -> out/R3.json, drv.pkl, gr.pkl
python3 fig3.py         # Figure 3
python3 task4.py        # Task 4: baselines, stability, injection, sanity, latency (Table 2) -> out/R4.json (~3 min)
python3 fig4.py         # Figure 4
python3 bonus.py        # Bonus: Markov regime dynamics, graph smoothing                     -> out/Rb.json
python3 export_csv.py   # human-readable derived files
