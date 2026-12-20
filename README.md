# Stage 2 · Model 1 — Baseline Logistic Regression

A Flask web app for fitting the **baseline multivariable logistic regression (Model 1)** of a Stage 2
analysis. Upload a master patient dataset, map the outcome and standard clinical covariates
(Age, Gender, CCI Score), check missingness, fit the model, and export the baseline metrics that
Model 2 needs for the **Likelihood Ratio Test (LRT)** and **ΔAUC** comparison.

## Features

- **Upload & inspection**: `.xlsx`, `.xls` and `.csv` uploads by drag-and-drop, up to 50 MB. Multi-sheet
  workbooks have a worksheet picker. The app shows N, column types, unique counts, missing values per column and
  the first 5 rows.
- **Column mapping**: you choose the outcome and the event value coded as 1. Covariates are picked from a
  filterable checklist, and each can be marked categorical. An optional patient ID column is carried into the
  export. Age, Gender, CCI and outcome-like columns are pre-selected.
- **Missing data**: a live warning banner appears when the selected columns contain missing values. You can run a
  **complete-case analysis** or generate a **missingness report** with per-column counts and missing patterns
  without fitting.
- **Model**: `statsmodels.api.Logit` on `Target ~ Covariate_1 + Covariate_2 + …`. Categorical covariates are
  treatment-coded, with the first sorted level as the reference.
  - Adjusted odds ratios `exp(β)`, 95% CIs `exp(conf_int())` and p-values
  - Baseline log-likelihood **LL₁** and degrees of freedom **df₁**
  - **AUROC** via `sklearn.metrics.roc_auc_score`, with a Hanley–McNeil 95% CI
  - Also LL_null, LR χ² against the null model, McFadden R², AIC/BIC, the Brier score and the Youden-optimal
    threshold
- **Safeguards**: the app checks for a non-binary outcome, constant or perfectly collinear covariates, too few rows,
  non-convergence, separation and low events-per-variable (EPV < 10).
- **Dashboard**: three metric cards (N and event rate, AUROC, LL₁), a styled pandas OR table with p < 0.05 rows
  in bold, an interactive Plotly ROC curve and a forest plot.
- **Excel export** for Model 2:

  | Sheet | Contents |
  | --- | --- |
  | `Model1_Summary` | `Metric` / `Value` / `Description` rows: `LL1`, `df1`, `N`, `AUROC` (+ CI), events, AIC/BIC, `coefficients_json`, … |
  | `Coefficients` | Term, β, SE, z, adjusted OR, 95% CI, p-value |
  | `Model1_Predictions` | Patient ID (or row number), observed outcome, predicted probability, logit |
  | `ROC_Curve` | Threshold, FPR, TPR |
  | `README` | How to compute the LRT and ΔAUC in Model 2 |

## Run locally

Requires Python 3.10+.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

flask --app app run --port 5051 --debug
# open http://127.0.0.1:5051
```

To try the app without your own data, click **Try the synthetic sample dataset**. It loads 800 synthetic patients
with Age, Gender, CCI_Score, BMI, Admission_Type, Frailty_Index and Mortality_30d, plus some missing values. To
regenerate it, run `python scripts/generate_sample_data.py`.

## Production

```bash
gunicorn --workers 2 --bind 0.0.0.0:8000 app:app
```

| Environment variable | Default | Purpose |
| --- | --- | --- |
| `SECRET_KEY` | generated and stored in `instance/secret_key` | Session signing key; set it explicitly in production |
| `MAX_UPLOAD_MB` | `50` | Maximum upload size |
| `LOG_LEVEL` | `INFO` | Logging level |

Each browser session gets a private workspace under `instance/workspaces/`. Workspace files are deleted after
24 hours. If you run several app servers, they must share `instance/`.

## Using the export in Model 2

```python
import pandas as pd
from scipy.stats import chi2

m1 = pd.read_excel("model1_baseline.xlsx", sheet_name="Model1_Summary", index_col="Metric")["Value"]
lr = 2 * (ll2 - float(m1["LL1"]))
p_lrt = chi2.sf(lr, df2 - int(m1["df1"]))
delta_auc = auc2 - float(m1["AUROC"])
```

The LRT is only valid for nested models fitted on the **same rows**. Use `Model1_Predictions` to align patients,
and use it for a paired DeLong test of ΔAUC.

## Tests

```bash
pip install pytest
python -m pytest -q
```

## Project layout

```
app.py                  Flask app: loading, inspection, preprocessing, modelling, plots, export, routes
templates/              Jinja templates (base, index, error)
static/                 styles.css, app.js (form behaviour, missingness banner, Plotly rendering)
sample_data/            Synthetic master patient dataset
scripts/                Sample data generator
tests/                  pytest suite
```
