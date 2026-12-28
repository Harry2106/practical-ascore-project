# Roadmap

Tick a box when the step is done **and** committed.

| Notebook | Course | Save to | Move to `src/ascore/` when stable |
|---|---|---|---|
| `01_eda` | Buổi 1 | `reports/figures/` | – |
| `02_feat_eng` | Buổi 2 | `data/processed/` | `features.py` |
| `03_feat_sel` | Buổi 3 | `configs/features.json` | `selection.py` |
| `04_build_model` | Buổi 3 | `models/lgbm_v1/` | – (`scripts/train.py`) |
| `05_evaluation` | Buổi 4 | `reports/`, `models/final_v1/` | `metrics.py` |
| `06_choose_cutoff` | Buổi 5 | `configs/config.yaml`, `reports/` | `scorecard.py` |
| `07_pipeline_check` | Buổi 6, 7 | MLflow, `scripts/score.py` | `validate.py` |
| `08_monitoring` | Buổi 8 | `reports/` | – |

- [ ] 01 EDA: bad rate, missing values, strange codes, a baseline Gini to beat
- [ ] 02 Features: one row per customer, nothing from after the application, train / valid / test
- [ ] 03 Selection: IV on train only, PSI function tested on shifted data
- [ ] 04 Model: Logistic Regression vs LightGBM, saved with its variable list
- [ ] 05 Evaluation: Gini, KS, gain table, observed vs expected bad rate, weak segments
- [ ] 06 Cut-off: chosen on valid, reported on test, with a sensitivity table
- [ ] 07 Pipeline: one command, input checks, same score as the notebook
- [ ] 08 Monitoring: PSI, Gini and O/E by month, with an action for each colour
- [ ] Finish: README results filled in, notebooks rerun from the top, tests pass
