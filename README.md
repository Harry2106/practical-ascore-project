# A-Score: application credit scoring

An end-to-end application scorecard on the public
[Home Credit Default Risk](https://www.kaggle.com/c/home-credit-default-risk) data:
from raw tables to a calibrated probability of default (PD), a score, and a cut-off chosen by expected profit.

> **Status:** in progress. Results are added here as each stage is finished.

## Results

| Metric | Validation | Test |
|---|---|---|
| Gini | 0.543 | 0.555 |
| KS | 0.409 | 0.417 |
| Observed / expected bad rate | 0.99 | 1.00 |
| Approval rate at chosen cut-off | – | – |

The final model combines five LightGBM sub-models, one per data source, with a Logistic Regression.
Rejecting the riskiest 10% of test customers would avoid 36% of the bads and lower the bad rate from 8.07% to 5.73%.
A single LightGBM ranks slightly better (test Gini 0.567), but the final model gives a sub-score per data source, so its decisions are easier to explain.

## Project layout

| Folder | What's inside |
|---|---|
| `configs/` | Settings and business assumptions |
| `notebooks/` | Exploration and analysis, numbered in order |
| `src/ascore/` | Reusable code |
| `scripts/` | Commands that run a full step |
| `models/` | One folder per model version (only the JSON records are in git) |
| `reports/` | Final charts and metrics |
| `docs/` | Roadmap and decision log |
| `tests/` | Automated checks |

## Run it

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
python -m pytest
```

Download the data from Kaggle into `data/raw/`. To keep it somewhere else, create
`configs/local.yaml` with one line: `raw_dir: /path/to/data`.

## Limitations

- The data has no application date, so there is no out-of-time test.
- Outcomes exist only for approved customers, so results don't describe rejected applicants.
- The final model was chosen between two candidates after seeing test results, for business reasons.
- The PD is less accurate for some groups, such as customers aged 20 to 30 (too high) and 50 to 60 (too low).
- LGD, revenue and funding cost are assumptions, not real portfolio figures.
