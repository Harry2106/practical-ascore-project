# A-Score project

Application credit scoring on Home Credit data. Python package `ascore` in `src/`, installed with `pip install -e ".[dev]"`.
Progress is in `docs/roadmap.md`. Settings are in `configs/config.yaml`.

## Where things go

| Thing | Place | In git? |
|---|---|---|
| Raw data | the folder in `raw_dir`; read only, never edit | No |
| Feature tables | `save_table(df, "train")` → `data/processed/` | No |
| Model | `save_model(model, "lgbm_v1", features=...)` → `models/lgbm_v1/` | JSON record only |
| Final chart | `save_figure(fig, "calibration")` → `reports/figures/` | Yes |
| Final metrics | `save_metrics({...}, "lgbm_v1")` → `reports/metrics/` | Yes |
| Setting or assumption | `configs/config.yaml` | Yes |
| Path on one computer | `configs/local.yaml` | No |
| Exploration | `notebooks/NN_topic.ipynb` | Yes |
| Function used twice | `src/ascore/<topic>.py`, with a test | Yes |
| Full step to rerun | `scripts/<verb>.py` | Yes |
| Important choice | one line in `docs/decisions.md` | Yes |

Helpers are in `src/ascore/storage.py`. Use them instead of writing paths by hand.

## Rules

- Choose variables, imputation values and bins on train only. Use valid for choices, test for one final report.
- Every feature must be known at application time.
- Never overwrite a model version. Make `lgbm_v2`.
- If a check or test fails, fix the code, not the check.
- Notebooks must run from top to bottom after a restart. Outputs may show charts and totals, not customer rows.
- Never commit data, `.pkl` files, passwords or absolute paths.
- Run `python -m pytest` before every commit.
