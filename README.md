# DFBC: Distribution-Free Boundary Calibration

Reference implementation of **DFBC** (Distribution-Free Boundary Calibration), a
semi-supervised local anomaly detection method that treats a small number of
labeled anomalies as *geometric counter-examples* for calibrating local
neighborhood boundaries, rather than as class prototypes.

Labeled anomalies influence the anomaly score only **indirectly**, through
boundary shrinkage, keeping the score rooted in local density rarity:

```
X_A  →  C_i (boundary conflict)  →  λ_i (calibrated deviation)
     →  r_i (calibrated boundary) →  ρ_i (local density)  →  s_i (anomaly score)
```

## Repository layout

```
dfbc/
├── data/                  Dataset registry (ADBench + OpenML) and loaders
├── methods/
│   ├── dfbc.py            DFBC and its 6 ablation variants
│   ├── bldod.py           BLDOD (unsupervised predecessor)
│   ├── unsupervised.py    PyOD unsupervised baselines (LOF/kNN/IForest/HBOS/ECOD/COPOD)
│   ├── semisup_baselines.py   DeepSAD / DevNet / PReNet
│   ├── new_baselines.py       RoSAS / AnoOnly / NNG-Mix wrappers
│   ├── _external/         Third-party baseline source (each retains its own LICENSE)
│   └── __init__.py        Algorithm registry
├── metrics.py             Evaluation metrics (ROC-AUC / PR-AUC / F1 / BA / Precision@k)
├── worker.py              Single-task runner (transductive semi-supervised protocol)
├── scheduler.py           CPU/GPU parallel scheduler
├── run.py                 Main experiment CLI
├── aggregate.py           Result aggregation
├── analysis/              Tables + statistical tests (Friedman / Nemenyi / Wilcoxon)
├── plotting/              Figures (CD diagram, sensitivity curves, boxplots, ...)
└── scripts/               Hyperparameter sensitivity & boundary-calibration diagnostics
```

## Installation

```bash
conda create -n dfbc python=3.9 && conda activate dfbc
pip install -r requirements.txt
pip install -e .
```

## Data

- **ADBench** (14 tabular datasets): download the *Classical* `.npz` files from the
  [ADBench repository](https://github.com/Minqi824/ADBench) and point the
  `ADBENCH_DATA` environment variable at the directory:
  ```bash
  export ADBENCH_DATA=/path/to/adbench/datasets/Classical
  ```
- **OpenML** (6 datasets): fetched automatically on first use via `openml`.

The exact dataset list is defined in [`dfbc/data/datasets.py`](dfbc/data/datasets.py).

## Reproducing the experiments

```bash
# Full benchmark (all methods × 20 datasets × 6 label budgets × 10 seeds)
python -m dfbc.run --dataset-root "$ADBENCH_DATA"

# Only the DFBC variants
python -m dfbc.run --dataset-root "$ADBENCH_DATA" \
    --algorithms DFBC-base DFBC-threshold DFBC-conflict \
                 DFBC-boundary DFBC-full DFBC-score-plus

# Aggregate → tables → figures
python -m dfbc.analysis.make_tables
python -m dfbc.plotting.make_figures --sensitivity-dir analysis_out

# Hyperparameter sensitivity + boundary-calibration mechanism diagnostics
python -m dfbc.scripts.sensitivity --hyperparam lambda_0_dfbc --output-dir analysis_out
python -m dfbc.scripts.diagnostics  --output-dir analysis_out
```

Runs are **resumable**: re-running a command skips tasks already marked
`status=ok` and only fills in failed / missing ones.

A quick smoke test:

```bash
python -m dfbc.run --dataset-root "$ADBENCH_DATA" \
    --datasets 6_cardio --algorithms IForest DFBC-full --n-a 10 --seeds 0
```

## Baselines

`dfbc/methods/_external/` bundles adapted source from the following projects,
used for comparison. Each retains its original license — please cite the
respective papers when using them:

- **RoSAS** — Xu et al. (`_external/rosas/`)
- **AnoOnly** — Wang et al. (`_external/anoonly/`)
- **NNG-Mix** — Cao et al. (`_external/nngmix/`)
- **DeepSAD** — Ruff et al. (used internally by AnoOnly / NNG-Mix)

## Citation

If you use this code, please cite the DFBC paper:

```bibtex
@article{dfbc,
  title   = {DFBC: Distribution-Free Boundary Calibration for Semi-supervised
             Local Anomaly Detection},
  author  = {<authors>},
  journal = {<journal>},
  year    = {<year>}
}
```

## License

Code in this repository, **excluding `dfbc/methods/_external/`**, may be released
under a license of your choice (e.g., MIT) — add a `LICENSE` file at the repo
root. Third-party baseline code under `_external/` is governed by its own
licenses, retained in the respective subdirectories.
