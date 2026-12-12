# CP219 Project 2: Context-aware, label-free scoring of bus-driver behaviour

**Team Cloud Walkers:** Pranav Jigar Thakkar (29038), Shiv Nitinkumar Patel (28829), Sachin (29200)

## Folder layout

| Folder | Contents |
|---|---|
| `report/` | `report.pdf` (6 pages), its LaTeX source and figures |
| `code/` | All Python scripts (run order in `run_all.sh`) |
| `out/` | Derived files: figures (PDF), result JSONs, `driver_scores.csv`, `grid_risk.csv`, `grid_adjacency_edges.csv` (inferred grid graph). The original data file is **not** included. |

## How to reproduce

1. Put `PROJECT_2_DATASET_FINAL.xlsx` into `code/` (or set the environment variable `DATA_XLSX=/path/to/file.xlsx`).
2. Run:
   ```bash
   cd code && bash run_all.sh
   ```
   This takes about 4 minutes on a laptop CPU and writes everything to `../out`.

- **Requirements:** Python 3.13, numpy, pandas, scipy, scikit-learn >= 1.3 (we used 1.9.1), matplotlib, openpyxl.
- **Random seed:** `SEED = 0` in `code/common.py` (all models, bootstraps, permutations; injection seeds 100-102).
- A clean re-run reproduced the reported numbers exactly.

## Which script makes which figure / table

| Output | Script(s) | Writes |
|---|---|---|
| Fig. 1 (PCA, t-SNE, choice of k) | `task1.py` (selection) → `task1b.py` (final clusters) → `task1fig.py` | `out/fig1.pdf` |
| Table 1 (regime profiles) | `task1b.py` (printed profile table) | |
| Fig. 2 + all Task 2 numbers (variance decomposition, grid graph/types, driver styles, early vs late) | `task2.py` | `out/R2.json`, `out/fig2.pdf` |
| Task 3 numbers, driver/grid scores, confidence (formula in `ctxscore.py`) | `task3.py` | `out/R3.json`, `driver_scores.csv`, `grid_risk.csv` |
| Fig. 3 | `fig3.py` | `out/fig3.pdf` |
| Table 2, Task 4 numbers (agreement, stability, injection, sanity, latency) | `task4.py` | `out/R4.json` |
| Fig. 4 | `fig4.py` | `out/fig4.pdf` |
| Bonus (regime Markov chain, graph smoothing) | `bonus.py` | `out/Rb.json` |

## Notes

- UMAP (umap-learn) was not installable in our environment, so t-SNE is the non-linear method.
- The physical threshold (harsh braking <= -0.306 g, i.e. 3.0 m/s²) is used only for the Task 4 sanity check, never for training or tuning.

## Contribution and AI-use statement

**Contributions** (work shared equally, about one third each; all three members reviewed the full report and code):

- **Pranav Jigar Thakkar (29038):** data cleaning and feature engineering (`common.py`), Task 1 (PCA, t-SNE, clustering and choice of k, regime naming; `task1.py`, `task1b.py`, `task1fig.py`), report sections 1-2.
- **Shiv Nitinkumar Patel (28829):** grid adjacency graph, Task 2 (driver vs. location, grid types, driver styles, within-drive change; `task2.py`), Task 3 score design, shrinkage and bootstrap confidence (`task3.py`, `ctxscore.py`, `fig3.py`), report sections 3-4.
- **Sachin (29200):** Task 4 benchmarking (baselines, stability, injection test, latency; `task4.py`, `fig4.py`), Bonus analysis (`bonus.py`), CSV export and `run_all.sh`/readme, report sections 5-7.


