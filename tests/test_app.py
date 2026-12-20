import io

import numpy as np
import pandas as pd
import pytest
import statsmodels.api as sm
from scipy import stats
from sklearn.metrics import roc_auc_score

import app as stage2
from app import AnalysisError, ModelSpec


@pytest.fixture()
def cohort() -> pd.DataFrame:
    rng = np.random.default_rng(7)
    n = 600
    age = rng.normal(70, 10, n).round()
    gender = rng.choice(["Female", "Male"], n)
    cci = rng.poisson(2, n).astype(float)
    dx = rng.choice([1, 2, 3], n)
    mpi = rng.choice(["Low", "Mid", "High"], n)
    logit = (-6 + 0.06 * age + 0.3 * (gender == "Male") + 0.25 * cci
             + 0.8 * (dx == 3) + 1.0 * (mpi == "High"))
    died = rng.binomial(1, 1 / (1 + np.exp(-logit)))
    frame = pd.DataFrame({"Patient_ID": range(1, n + 1), "Age": age, "Gender": gender, "CCI_Score": cci,
                          "Dx": dx, "MPI": mpi, "fu1ybin": died})
    frame.loc[:9, "Age"] = np.nan
    frame.loc[10:14, "Dx"] = np.nan
    return frame


def spec(**overrides) -> ModelSpec:
    values = dict(target="fu1ybin", covariates=["Age", "Gender", "CCI_Score"], clusters=["Dx", "MPI"],
                  cluster_refs={"Dx": "1", "MPI": "Low"}, event_value="1")
    values.update(overrides)
    return ModelSpec(**values)


@pytest.fixture()
def client(tmp_path):
    stage2.app.config.update(TESTING=True, WORKSPACE_DIR=tmp_path)
    with stage2.app.test_client() as client:
        yield client


# --------------------------------------------------------------- Analysis


def _reference_fit(frame: pd.DataFrame, mpi_ref: str = "Low"):
    complete = frame.dropna()
    y = complete["fu1ybin"]
    X1 = sm.add_constant(pd.DataFrame({
        "Age": complete["Age"], "Gender[T.Male]": (complete["Gender"] == "Male").astype(float),
        "CCI_Score": complete["CCI_Score"],
    }))
    dx = pd.get_dummies(complete["Dx"].astype(int).astype(str), prefix="Dx", dtype=float).drop(columns="Dx_1")
    mpi = pd.get_dummies(complete["MPI"], prefix="MPI", dtype=float).drop(columns=f"MPI_{mpi_ref}")
    X2 = pd.concat([X1, dx, mpi], axis=1)
    return y, sm.Logit(y, X1).fit(disp=False), X1, sm.Logit(y, X2).fit(disp=False), X2


def test_both_models_and_lrt_match_reference(cohort):
    results = stage2.run_stage2_analysis(cohort, spec(), {"filename": "x.csv"})
    y, fit1, X1, fit2, X2 = _reference_fit(cohort)

    assert results["n"] == len(y) == 585
    assert results["n_excluded"] == 15
    assert results["model1"]["ll"] == pytest.approx(fit1.llf)
    assert results["model2"]["ll"] == pytest.approx(fit2.llf)
    assert (results["model1"]["df"], results["model2"]["df"]) == (3, 7)

    lr = 2 * (fit2.llf - fit1.llf)
    assert results["lrt"]["lr_stat"] == pytest.approx(lr)
    assert results["lrt"]["df_diff"] == 4
    assert results["lrt"]["p_value"] == pytest.approx(stats.chi2.sf(lr, 4))

    auc1, auc2 = roc_auc_score(y, fit1.predict(X1)), roc_auc_score(y, fit2.predict(X2))
    assert results["model1"]["auroc"] == pytest.approx(auc1)
    assert results["delta_auc"] == pytest.approx(auc2 - auc1)
    assert results["delong"]["delta"] == pytest.approx(auc2 - auc1)

    m2 = results["model2"]["or_table"].set_index("Term")
    assert m2.loc["Dx[T.3]", "Adjusted OR"] == pytest.approx(np.exp(fit2.params["Dx_3"]))
    assert m2.loc["MPI[T.High]", "95% CI Lower"] == pytest.approx(np.exp(fit2.conf_int().loc["MPI_High", 0]))


def test_reference_cluster_selection_changes_dummies(cohort):
    results = stage2.run_stage2_analysis(cohort, spec(cluster_refs={"Dx": "1", "MPI": "High"}), {})
    terms = set(results["model2"]["or_table"]["Term"])
    assert {"MPI[T.Low]", "MPI[T.Mid]"} <= terms and "MPI[T.High]" not in terms
    _, _, _, fit2, _ = _reference_fit(cohort, mpi_ref="High")
    assert results["model2"]["ll"] == pytest.approx(fit2.llf)


def test_unknown_reference_cluster_is_rejected(cohort):
    with pytest.raises(AnalysisError, match="Reference cluster"):
        stage2.run_stage2_analysis(cohort, spec(cluster_refs={"Dx": "9", "MPI": "Low"}), {})


def test_delong_matches_bootstrap(cohort):
    results = stage2.run_stage2_analysis(cohort, spec(), {})
    preds = results["predictions"]
    y, p1, p2 = (preds[c].to_numpy() for c in ("Observed", "Model 1 probability", "Model 2 probability"))
    rng = np.random.default_rng(1)
    deltas = []
    for _ in range(1000):
        i = rng.integers(0, len(y), len(y))
        deltas.append(roc_auc_score(y[i], p2[i]) - roc_auc_score(y[i], p1[i]))
    assert results["delong"]["se"] == pytest.approx(np.std(deltas), rel=0.15)


def test_non_binary_outcome_is_rejected(cohort):
    cohort["fu1ybin"] = np.arange(len(cohort)) % 3
    with pytest.raises(AnalysisError, match="must be binary"):
        stage2.run_stage2_analysis(cohort, spec(event_value=None), {})


def test_cluster_duplicating_another_is_collinear(cohort):
    cohort["Dx_copy"] = cohort["Dx"]
    with pytest.raises(AnalysisError, match="collinear"):
        stage2.run_stage2_analysis(cohort, spec(clusters=["Dx", "Dx_copy"], cluster_refs={"Dx": "1", "Dx_copy": "1"}), {})


def test_cluster_level_without_events_warns(cohort):
    cohort.loc[cohort["MPI"] == "Mid", "fu1ybin"] = 0
    results = stage2.run_stage2_analysis(cohort, spec(), {})
    assert any("MPI = Mid has no events" in w for w in results["warnings"])


def test_parse_spec_rejects_overlap(cohort):
    from werkzeug.datastructures import MultiDict
    form = MultiDict([("target", "fu1ybin"), ("covariates", "Age"), ("clusters", "Age")])
    with pytest.raises(AnalysisError, match="both a confounder and a cluster"):
        stage2.parse_model_spec(form, cohort)
    form = MultiDict([("target", "fu1ybin"), ("covariates", "Age")])
    with pytest.raises(AnalysisError, match="cluster variable"):
        stage2.parse_model_spec(form, cohort)


def test_clean_dataframe_normalises_tokens_and_numbers():
    raw = pd.DataFrame({" Age ": ["50", "NA", " 61 "], "Sex": ["M", "", "F"], "Id": [1, 2, 3],
                        "Empty": [None, None, None]})
    cleaned = stage2.clean_dataframe(raw)
    assert list(cleaned.columns) == ["Age", "Sex", "Id"]
    assert cleaned["Age"].tolist()[0] == 50 and pd.isna(cleaned["Age"][1])
    assert pd.isna(cleaned["Sex"][1])


def test_semicolon_and_single_column_csv():
    assert list(stage2.read_csv_bytes(b"a;b\n1;2\n").columns) == ["a", "b"]
    assert list(stage2.read_csv_bytes(b"only\n1\n2\n").columns) == ["only"]


def test_summary_csv_structure(cohort):
    results = stage2.run_stage2_analysis(cohort, spec(), {"filename": "x.csv"})
    summary = pd.read_csv(stage2.build_summary_csv(results), encoding="utf-8-sig")
    assert list(summary.columns) == stage2.SUMMARY_COLUMNS
    rows = summary.set_index("item")
    assert float(rows.loc["LR_stat", "comparison"]) == pytest.approx(results["lrt"]["lr_stat"], rel=1e-5)
    assert float(rows.loc["log_likelihood", "model_2_estimate"]) == pytest.approx(results["model2"]["ll"], rel=1e-5)
    assert pd.isna(rows.loc["Dx[T.3]", "model_1_estimate"])
    assert float(rows.loc["Age", "model_1_estimate"]) > 1


# ----------------------------------------------------------------- Routes

FORM = {
    "target": "fu1ybin", "event_value": "1", "covariates": ["Age", "Gender", "CCI_Score"],
    "clusters": ["Dx", "MPI"], "ref::Dx": "1", "ref::MPI": "Low", "id_column": "Patient_ID",
    "missing_strategy": "complete_case",
}


def _upload(client, frame: pd.DataFrame, name="data.csv"):
    if name.endswith(".csv"):
        payload = frame.to_csv(index=False).encode()
    else:
        buffer = io.BytesIO()
        frame.to_excel(buffer, index=False)
        payload = buffer.getvalue()
    return client.post("/upload", data={"dataset": (io.BytesIO(payload), name)},
                       content_type="multipart/form-data", follow_redirects=True)


def test_full_flow(client, cohort):
    page = _upload(client, cohort, "cohort.xlsx")
    assert b"Phenotype cluster variables" in page.data and b'name="ref::Dx"' in page.data

    missing = client.get("/api/missingness?col=Age&col=Dx").get_json()
    assert missing["rows_with_missing"] == 15

    response = client.post("/analyze", data=FORM)
    assert response.headers["Location"].endswith("/dashboard")
    page = client.get("/dashboard")
    assert b"Model 2 AUROC" in page.data and b"Likelihood ratio test" in page.data
    assert b"Side-by-side odds ratio comparison" in page.data and b"1.00 (ref)" in page.data

    export = client.get("/export_summary")
    assert export.status_code == 200 and export.mimetype == "text/csv"
    assert client.get("/export").status_code == 200


def test_dashboard_without_results_redirects(client):
    assert client.get("/dashboard").status_code == 302
    assert client.get("/export_summary").status_code == 302


def test_report_strategy_does_not_fit(client, cohort):
    _upload(client, cohort)
    page = client.post("/analyze", data={**FORM, "missing_strategy": "report"}, follow_redirects=True)
    assert b"Missingness report" in page.data
    assert client.get("/dashboard").status_code == 302


def test_rejects_bad_files(client):
    for payload, name, message in [(b"x", "notes.txt", b"Unsupported file type"),
                                   (b"", "empty.csv", b"empty"),
                                   (b"not a workbook", "bad.xlsx", b"Could not read the Excel file")]:
        page = client.post("/upload", data={"dataset": (io.BytesIO(payload), name)},
                           content_type="multipart/form-data", follow_redirects=True)
        assert message in page.data


def test_multi_sheet_workbook_switching(client, cohort):
    buffer = io.BytesIO()
    with pd.ExcelWriter(buffer) as writer:
        pd.DataFrame({"notes": ["cover"]}).to_excel(writer, sheet_name="Cover", index=False)
        cohort.to_excel(writer, sheet_name="Patients", index=False)
    client.post("/upload", data={"dataset": (io.BytesIO(buffer.getvalue()), "book.xlsx")},
                content_type="multipart/form-data")
    page = client.post("/sheet", data={"sheet": "Patients"}, follow_redirects=True)
    assert b"Switched to worksheet" in page.data and b"CCI_Score" in page.data


def test_cross_site_post_is_blocked(client):
    assert client.post("/reset", headers={"Sec-Fetch-Site": "cross-site"}).status_code == 403


def test_column_names_are_escaped(client, cohort):
    evil = "<script>alert(1)</script>"
    _upload(client, cohort.rename(columns={"Age": evil}))
    client.post("/analyze", data={**FORM, "covariates": [evil, "Gender"]})
    page = client.get("/dashboard")
    assert page.status_code == 200
    assert evil.encode() not in page.data
