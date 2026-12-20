import io

import numpy as np
import pandas as pd
import pytest
import statsmodels.api as sm
from sklearn.metrics import roc_auc_score

import app as model_app
from app import AnalysisError, ModelSpec


@pytest.fixture()
def patients() -> pd.DataFrame:
    rng = np.random.default_rng(7)
    n = 400
    age = rng.normal(65, 12, n).round()
    gender = rng.choice(["Female", "Male"], n)
    cci = rng.poisson(2, n).astype(float)
    logit = -6 + 0.07 * age + 0.4 * (gender == "Male") + 0.3 * cci
    died = rng.binomial(1, 1 / (1 + np.exp(-logit)))
    frame = pd.DataFrame({"Patient_ID": range(1, n + 1), "Age": age, "Gender": gender,
                          "CCI_Score": cci, "Mortality": np.where(died == 1, "Dead", "Alive")})
    frame.loc[:9, "Age"] = np.nan
    return frame


@pytest.fixture()
def client(tmp_path):
    model_app.app.config.update(TESTING=True, WORKSPACE_DIR=tmp_path)
    with model_app.app.test_client() as client:
        yield client


def spec(**overrides) -> ModelSpec:
    values = dict(target="Mortality", covariates=["Age", "Gender", "CCI_Score"], event_value="Dead")
    values.update(overrides)
    return ModelSpec(**values)


# --------------------------------------------------------------- Analysis


def test_model1_matches_statsmodels_and_sklearn(patients):
    results = model_app.run_model1(patients, spec(), {"filename": "x.csv"})

    complete = patients.dropna()
    X = sm.add_constant(pd.DataFrame({
        "Age": complete["Age"], "Gender[T.Male]": (complete["Gender"] == "Male").astype(float),
        "CCI_Score": complete["CCI_Score"],
    }))
    y = (complete["Mortality"] == "Dead").astype(int)
    reference = sm.Logit(y, X).fit(disp=False)

    assert results["n"] == len(complete) == 390
    assert results["n_excluded"] == 10
    assert results["ll1"] == pytest.approx(reference.llf)
    assert results["df1"] == 3
    assert results["auroc"] == pytest.approx(roc_auc_score(y, reference.predict(X)))
    table = results["or_table"].set_index("Term")
    assert table.loc["Age", "Adjusted OR"] == pytest.approx(np.exp(reference.params["Age"]))
    assert table.loc["Gender[T.Male]", "95% CI Upper"] == pytest.approx(np.exp(reference.conf_int().loc["Gender[T.Male]", 1]))
    assert table.loc["Gender[T.Male]", "Predictor"] == "Gender: Male vs Female"
    lo, hi = results["auroc_ci"]
    assert lo < results["auroc"] < hi


def test_non_binary_outcome_is_rejected(patients):
    patients["Mortality"] = np.arange(len(patients)) % 3
    with pytest.raises(AnalysisError, match="must be binary"):
        model_app.run_model1(patients, spec(event_value=None), {})


def test_collinear_covariates_are_rejected(patients):
    patients["Age2"] = patients["Age"] * 2
    with pytest.raises(AnalysisError, match="collinear"):
        model_app.run_model1(patients, spec(covariates=["Age", "Age2"]), {})


def test_constant_covariate_is_rejected(patients):
    patients["Site"] = "A"
    with pytest.raises(AnalysisError, match="single value"):
        model_app.run_model1(patients, spec(covariates=["Age", "Site"]), {})


def test_low_epv_produces_warning(patients):
    small = patients.dropna().head(40)
    results = model_app.run_model1(small, spec(), {})
    assert any("events per variable" in w for w in results["warnings"])


def test_clean_dataframe_normalises_tokens_and_numbers():
    raw = pd.DataFrame({" Age ": ["50", "NA", " 61 "], "Sex": ["M", "", "F"], "Id": [1, 2, 3],
                        "Empty": [None, None, None]})
    cleaned = model_app.clean_dataframe(raw)
    assert list(cleaned.columns) == ["Age", "Sex", "Id"]
    assert cleaned["Age"].tolist()[0] == 50 and pd.isna(cleaned["Age"][1])
    assert pd.isna(cleaned["Sex"][1])


def test_semicolon_and_single_column_csv():
    assert list(model_app.read_csv_bytes(b"a;b\n1;2\n").columns) == ["a", "b"]
    assert list(model_app.read_csv_bytes(b"only\n1\n2\n").columns) == ["only"]


def test_export_workbook_contains_model2_inputs(patients):
    results = model_app.run_model1(patients, spec(id_column="Patient_ID"), {"filename": "x.csv"})
    sheets = pd.read_excel(model_app.build_export_workbook(results), sheet_name=None)
    assert {"Model1_Summary", "Coefficients", "Model1_Predictions", "ROC_Curve", "README"} <= set(sheets)
    summary = sheets["Model1_Summary"].set_index("Metric")["Value"]
    assert float(summary["LL1"]) == pytest.approx(results["ll1"])
    assert int(summary["df1"]) == 3
    assert float(summary["AUROC"]) == pytest.approx(results["auroc"])
    assert "Patient_ID" in sheets["Model1_Predictions"].columns


# ----------------------------------------------------------------- Routes


def _upload(client, frame: pd.DataFrame, name="data.csv"):
    if name.endswith(".csv"):
        payload = frame.to_csv(index=False).encode()
    else:
        buffer = io.BytesIO()
        frame.to_excel(buffer, index=False)
        payload = buffer.getvalue()
    return client.post("/upload", data={"dataset": (io.BytesIO(payload), name)},
                       content_type="multipart/form-data", follow_redirects=True)


def test_full_flow(client, patients):
    page = _upload(client, patients, "patients.xlsx")
    assert b"Dataset inspection" in page.data and b"400" in page.data

    missing = client.get("/api/missingness?col=Age&col=Mortality").get_json()
    assert missing["rows_with_missing"] == 10

    page = client.post("/analyze", data={
        "target": "Mortality", "event_value": "Dead", "covariates": ["Age", "Gender", "CCI_Score"],
        "id_column": "Patient_ID", "missing_strategy": "complete_case",
    }, follow_redirects=True)
    assert b"Baseline AUROC" in page.data and b"Adjusted odds ratios" in page.data

    export = client.get("/export")
    assert export.status_code == 200
    assert export.headers["Content-Disposition"].startswith("attachment;")


def test_report_strategy_does_not_fit(client, patients):
    _upload(client, patients)
    page = client.post("/analyze", data={
        "target": "Mortality", "covariates": ["Age"], "missing_strategy": "report",
    }, follow_redirects=True)
    assert b"Missingness report" in page.data
    assert b"Baseline AUROC" not in page.data


def test_rejects_bad_extension_and_empty_file(client):
    page = client.post("/upload", data={"dataset": (io.BytesIO(b"x"), "notes.txt")},
                       content_type="multipart/form-data", follow_redirects=True)
    assert b"Unsupported file type" in page.data
    page = client.post("/upload", data={"dataset": (io.BytesIO(b""), "empty.csv")},
                       content_type="multipart/form-data", follow_redirects=True)
    assert b"empty" in page.data


def test_corrupt_excel_shows_error(client):
    page = client.post("/upload", data={"dataset": (io.BytesIO(b"not a workbook"), "bad.xlsx")},
                       content_type="multipart/form-data", follow_redirects=True)
    assert b"Could not read the Excel file" in page.data


def test_multi_sheet_workbook_switching(client, patients):
    buffer = io.BytesIO()
    with pd.ExcelWriter(buffer) as writer:
        pd.DataFrame({"notes": ["cover"]}).to_excel(writer, sheet_name="Cover", index=False)
        patients.to_excel(writer, sheet_name="Patients", index=False)
    client.post("/upload", data={"dataset": (io.BytesIO(buffer.getvalue()), "book.xlsx")},
                content_type="multipart/form-data")
    page = client.post("/sheet", data={"sheet": "Patients"}, follow_redirects=True)
    assert b"Switched to worksheet" in page.data and b"CCI_Score" in page.data


def test_cross_site_post_is_blocked(client):
    response = client.post("/reset", headers={"Sec-Fetch-Site": "cross-site"})
    assert response.status_code == 403


def test_column_names_are_escaped(client, patients):
    patients = patients.rename(columns={"Age": "<script>alert(1)</script>"})
    _upload(client, patients)
    page = client.post("/analyze", data={
        "target": "Mortality", "covariates": ["<script>alert(1)</script>", "Gender"],
        "missing_strategy": "complete_case",
    }, follow_redirects=True)
    assert b"<script>alert(1)</script>" not in page.data
