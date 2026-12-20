# Stage 2 · Hierarchical Logistic Regression (Model 1 vs Model 2)

A Flask dashboard for the Stage 2 analysis. Upload one master patient dataset, choose the outcome, the baseline
confounders and the phenotype cluster columns (e.g. Dx, Rx, MPI) with a reference cluster for each, then fit:

- **Model 1 (baseline):** `Logit(y, baseline confounders)`
- **Model 2 (full):** `Logit(y, baseline confounders + cluster dummy terms)`

Both models are fitted on the **same complete-case rows**, so they are nested. The app then reports the
**Likelihood Ratio Test** and the **discrimination gain (ΔAUC)**.

## Workflow

1. **Upload:** drag and drop `.xlsx`, `.xls` or `.csv` up to 50 MB. Multi-sheet workbooks have a worksheet picker.
   The inspection panel shows N, column types, unique levels, missing values and the first 5 rows.
2. **Configure:**
   - **Dependent variable (y):** a binary outcome such as `fu1ybin` (12-month mortality), plus the value coded
     as the event.
   - **Baseline confounders (X₁):** a checklist, e.g. Age, Gender, CCI Score. Text columns are dummy-coded with
     the first level as the reference.
   - **Phenotype cluster variables (X₂):** a checklist with a **reference cluster dropdown** for each column. The
     dropdown shows the n of every cluster.
   - **Missing data:** a live banner flags missing values in any model column. You can run a complete-case
     analysis or generate a missingness report.
3. **Dashboard** (`/dashboard`):
   - **Summary cards:** Model 1 AUROC, Model 2 AUROC, ΔAUC (green when positive) and the LRT χ² and p-value
     (bold green when p < 0.05)
   - **Fit comparison:** LL, df, LR statistic, AUROC, AIC, BIC, McFadden R² and Brier score side by side
   - **Overlaid ROC curves:** blue for Model 1, red for Model 2 and dashed grey for chance, using interactive
     Plotly
   - **Forest plot:** adjusted ORs from both models on a log scale
   - **Side-by-side OR table:** aOR (95% CI) and p for each model, grouped by confounders and by cluster domain.
     Reference rows show n and events, and significant cluster effects are highlighted.
4. **Export:**
   - `GET /export_summary`: structured CSV, described below
   - `GET /export`: Excel workbook with Summary, per-model coefficients, per-patient predictions from both models,
     and the ROC curves

## Statistics

| Quantity | Computation |
| --- | --- |
| Cluster encoding | `pd.get_dummies(cluster, drop_first=False)`, then the selected reference column is dropped |
| Odds ratios, 95% CI, p | `exp(params)`, `exp(conf_int())`, `pvalues` from `statsmodels.api.Logit` |
| LL₁, LL₂ / df₁, df₂ | `result.llf` / `result.df_model` (predictors excluding the intercept) |
| LRT | `ll_diff = LL₂ − LL₁`, `LR_stat = 2 × ll_diff`, `df_diff = df₂ − df₁`, `p = scipy.stats.chi2.sf(LR_stat, df_diff)` |
| AUROC | `sklearn.metrics.roc_auc_score` (apparent), Hanley–McNeil 95% CI |
| ΔAUC | `AUC₂ − AUC₁`, with a paired DeLong 95% CI and p-value |

For nested models the LRT is the primary test of added value. DeLong is conservative in that setting and is
shown for reference. The app also warns about low events per variable, cluster levels without events
(separation), non-convergence and collinear predictors.

### Summary CSV layout

There is one row per item, with these columns: `section, item, description, model_1_estimate, model_1_ci_lower,
model_1_ci_upper, model_1_p_value, model_2_estimate, model_2_ci_lower, model_2_ci_upper, model_2_p_value,
comparison`. The sections are:

- **`study`:** source file, outcome, formulas and exclusions
- **`model_fit`:** N, events, LL, df, AIC, BIC, R² and Brier score; `comparison` holds Model 2 − Model 1
- **`discrimination`:** AUROC with CIs; `comparison` holds ΔAUC
- **`comparison`:** LR statistic, df, p and ΔAUC with its DeLong CI and p-value
- **`odds_ratio`:** the adjusted OR, CI and p for each term in each model; reference clusters are listed with
  OR = 1

## Run locally

Requires Python 3.10+.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

flask --app app run --port 5051 --debug
# open http://127.0.0.1:5051
```

To try the app without your own data, click **Try the synthetic sample cohort**. It loads 1,200 synthetic patients
with Age, Gender, CCI_Score, Dx_Cluster, Rx_Cluster, MPI_Cluster and `fu1ybin`. To regenerate it, run
`python scripts/generate_sample_data.py`.

## Production

```bash
gunicorn --workers 2 --bind 0.0.0.0:8000 app:app
```

| Environment variable | Default | Purpose |
| --- | --- | --- |
| `SECRET_KEY` | generated and stored in `instance/secret_key` | Session signing key; set it explicitly in production |
| `MAX_UPLOAD_MB` | `50` | Maximum upload size |
| `LOG_LEVEL` | `INFO` | Logging level |

Uploaded datasets and results are stored per browser session in `uploads/` and deleted after 24 hours. If you run
several app servers, they must share that directory.

## Tests

```bash
pip install pytest
python -m pytest -q
```

## Project layout

```
app.py                          Flask app: loading, inspection, encoding, both models, LRT/ΔAUC, plots, exports, routes
requirements.txt
templates/
  base.html                     Layout, header and navigation
  index.html                    Upload, inspection and model configuration
  dashboard.html                Comparison cards, fit table, ROC/forest plots and OR table
  _missingness_tables.html      Shared missingness tables
static/                         styles.css, app.js (form logic, missingness banner, Plotly rendering)
uploads/                        Per-session working files (git-ignored)
sample_data/stage2_cohort.csv   Synthetic sample cohort
scripts/generate_sample_data.py
tests/test_app.py               pytest suite
```
