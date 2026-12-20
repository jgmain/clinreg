"""
Stage 2 · Model 1 — Baseline Logistic Regression web application.

Researchers upload a master patient dataset (.xlsx / .xls / .csv), map the
outcome and baseline covariates (e.g. Age, Gender, CCI Score), fit a
multivariable logistic regression with statsmodels, evaluate discrimination
(AUROC) and export the baseline metrics that Model 2 needs for the
Likelihood Ratio Test (LRT) and ΔAUC comparison.

The module is organised top-to-bottom as:

    1. Configuration & app setup
    2. Errors
    3. Per-session workspace storage
    4. File loading & cleaning
    5. Dataset inspection
    6. Model specification & preprocessing
    7. Model fitting & metrics
    8. Presentation (tables & plots)
    9. Excel export
   10. Routes & error handlers

Run locally:  flask --app app run --port 5051 --debug
Production:   gunicorn --workers 2 --bind 0.0.0.0:8000 app:app
"""

from __future__ import annotations

import csv
import html
import io
import json
import logging
import os
import pickle
import re
import secrets
import time
import uuid
import warnings
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import plotly
import plotly.graph_objects as go
import statsmodels.api as sm
from flask import (
    Flask,
    abort,
    flash,
    jsonify,
    redirect,
    render_template,
    request,
    send_file,
    session,
    url_for,
)
from pandas.api.types import is_bool_dtype, is_datetime64_any_dtype, is_numeric_dtype
from sklearn.metrics import brier_score_loss, roc_auc_score, roc_curve
from statsmodels.tools.sm_exceptions import (
    ConvergenceWarning,
    HessianInversionWarning,
    PerfectSeparationError,
    PerfectSeparationWarning,
)
from werkzeug.exceptions import HTTPException, RequestEntityTooLarge
from werkzeug.utils import secure_filename

# ---------------------------------------------------------------------------
# 1. Configuration & app setup
# ---------------------------------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent
INSTANCE_DIR = BASE_DIR / "instance"
SAMPLE_DATASET = BASE_DIR / "sample_data" / "master_patient_dataset.csv"
PLOTLY_JS = Path(plotly.__file__).parent / "package_data" / "plotly.min.js"

ALLOWED_EXTENSIONS = {".csv", ".xlsx", ".xls"}
MAX_UPLOAD_MB = int(os.environ.get("MAX_UPLOAD_MB", "50"))
WORKSPACE_RETENTION_HOURS = 24

PREVIEW_ROWS = 5
SIGNIFICANCE_LEVEL = 0.05
MIN_EVENTS_PER_VARIABLE = 10
MAX_OUTCOME_LEVELS = 20
MAX_CATEGORICAL_LEVELS = 25
LOGIT_MAX_ITER = 200

NA_TOKENS = {"", "na", "n/a", "nan", "null", "none", "missing", "."}

logging.basicConfig(
    level=os.environ.get("LOG_LEVEL", "INFO"),
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)
logger = logging.getLogger("model1")


def _load_secret_key() -> str:
    """Use SECRET_KEY from the environment, else a key persisted on disk so
    sessions survive restarts and are shared across worker processes."""
    env_key = os.environ.get("SECRET_KEY")
    if env_key:
        return env_key
    INSTANCE_DIR.mkdir(parents=True, exist_ok=True)
    key_file = INSTANCE_DIR / "secret_key"
    if not key_file.exists():
        try:
            with open(key_file, "x", encoding="utf-8") as fh:
                fh.write(secrets.token_hex(32))
            key_file.chmod(0o600)
        except FileExistsError:
            pass
    return key_file.read_text(encoding="utf-8").strip()


app = Flask(__name__, instance_path=str(INSTANCE_DIR))
app.config.update(
    SECRET_KEY=_load_secret_key(),
    MAX_CONTENT_LENGTH=MAX_UPLOAD_MB * 1024 * 1024,
    SESSION_COOKIE_HTTPONLY=True,
    SESSION_COOKIE_SAMESITE="Lax",
    WORKSPACE_DIR=INSTANCE_DIR / "workspaces",
)


# ---------------------------------------------------------------------------
# 2. Errors
# ---------------------------------------------------------------------------


class AnalysisError(Exception):
    """An expected, user-facing problem; the message is safe to display."""


# ---------------------------------------------------------------------------
# 3. Per-session workspace storage
#
# DataFrames are too large for a cookie session, so each browser session gets
# a random workspace id and its dataset/results are pickled to disk under it.
# Only files written by this app are ever unpickled.
# ---------------------------------------------------------------------------

_WORKSPACE_ID_RE = re.compile(r"^[0-9a-f]{32}$")


def _workspace_dir() -> Path:
    path = Path(app.config["WORKSPACE_DIR"])
    path.mkdir(parents=True, exist_ok=True)
    return path


def get_workspace_id(create: bool = False) -> str | None:
    workspace_id = session.get("workspace_id")
    if isinstance(workspace_id, str) and _WORKSPACE_ID_RE.match(workspace_id):
        return workspace_id
    if not create:
        return None
    workspace_id = uuid.uuid4().hex
    session["workspace_id"] = workspace_id
    return workspace_id


def _object_path(workspace_id: str, name: str) -> Path:
    return _workspace_dir() / f"{workspace_id}_{name}.pkl"


def save_object(name: str, obj: Any) -> None:
    workspace_id = get_workspace_id(create=True)
    path = _object_path(workspace_id, name)
    tmp_path = path.with_suffix(".tmp")
    with open(tmp_path, "wb") as fh:
        pickle.dump(obj, fh, protocol=pickle.HIGHEST_PROTOCOL)
    tmp_path.replace(path)


def load_object(name: str) -> Any | None:
    workspace_id = get_workspace_id()
    if workspace_id is None:
        return None
    path = _object_path(workspace_id, name)
    if not path.exists():
        return None
    try:
        with open(path, "rb") as fh:
            return pickle.load(fh)
    except (OSError, pickle.UnpicklingError, EOFError, AttributeError, ImportError):
        logger.exception("Discarding unreadable workspace file %s", path.name)
        path.unlink(missing_ok=True)
        return None


def delete_object(name: str) -> None:
    workspace_id = get_workspace_id()
    if workspace_id:
        _object_path(workspace_id, name).unlink(missing_ok=True)


def purge_stale_workspaces() -> None:
    cutoff = time.time() - WORKSPACE_RETENTION_HOURS * 3600
    for path in _workspace_dir().glob("*.pkl"):
        try:
            if path.stat().st_mtime < cutoff:
                path.unlink()
        except OSError:
            logger.warning("Could not remove stale workspace file %s", path.name)


# ---------------------------------------------------------------------------
# 4. File loading & cleaning
# ---------------------------------------------------------------------------


def get_extension(filename: str) -> str:
    extension = Path(filename or "").suffix.lower()
    if extension not in ALLOWED_EXTENSIONS:
        allowed = ", ".join(sorted(ALLOWED_EXTENSIONS))
        raise AnalysisError(f"Unsupported file type '{extension or 'none'}'. Upload one of: {allowed}.")
    return extension


def _detect_delimiter(text_sample: str) -> str:
    try:
        return csv.Sniffer().sniff(text_sample, delimiters=",;\t|").delimiter
    except csv.Error:
        return ","


def read_csv_bytes(raw: bytes) -> pd.DataFrame:
    for encoding in ("utf-8-sig", "cp1252", "latin-1"):
        try:
            sample = raw[:65536].decode(encoding)
        except UnicodeDecodeError:
            continue
        delimiter = _detect_delimiter(sample)
        try:
            return pd.read_csv(io.BytesIO(raw), sep=delimiter, encoding=encoding)
        except UnicodeDecodeError:
            continue
        except pd.errors.EmptyDataError as exc:
            raise AnalysisError("The CSV file is empty.") from exc
        except pd.errors.ParserError as exc:
            raise AnalysisError(f"Could not parse the CSV file: {exc}") from exc
    raise AnalysisError("Could not decode the CSV file. Save it as UTF-8 and try again.")


def read_excel_bytes(raw: bytes, extension: str, sheet: str | None = None) -> tuple[pd.DataFrame, str, list[str]]:
    engine = "openpyxl" if extension == ".xlsx" else "xlrd"
    try:
        with pd.ExcelFile(io.BytesIO(raw), engine=engine) as workbook:
            sheet_names = [str(name) for name in workbook.sheet_names]
            if not sheet_names:
                raise AnalysisError("The workbook contains no sheets.")
            chosen = sheet if sheet in sheet_names else sheet_names[0]
            frame = pd.read_excel(workbook, sheet_name=chosen)
    except AnalysisError:
        raise
    except Exception as exc:  # openpyxl/xlrd raise many unrelated types for corrupt files
        logger.warning("Excel read failed: %s", exc)
        raise AnalysisError(
            "Could not read the Excel file. Make sure it is a valid, unencrypted "
            f"{extension} workbook (error: {type(exc).__name__})."
        ) from exc
    return frame, chosen, sheet_names


def _deduplicate(names: list[str]) -> list[str]:
    seen: dict[str, int] = {}
    result = []
    for name in names:
        if name in seen:
            seen[name] += 1
            result.append(f"{name}_{seen[name]}")
        else:
            seen[name] = 0
            result.append(name)
    return result


def clean_dataframe(frame: pd.DataFrame) -> pd.DataFrame:
    """Normalise headers, blank/NA tokens and numeric-looking text columns."""
    frame = frame.copy()
    frame.columns = _deduplicate(
        [str(col).strip() or f"Column_{i + 1}" for i, col in enumerate(frame.columns)]
    )
    frame = frame.dropna(how="all").dropna(axis=1, how="all")

    for col in frame.columns:
        series = frame[col]
        if is_numeric_dtype(series) or is_datetime64_any_dtype(series):
            continue
        stripped = series.map(lambda v: v.strip() if isinstance(v, str) else v)
        is_na_token = stripped.map(lambda v: isinstance(v, str) and v.lower() in NA_TOKENS)
        stripped = stripped.mask(is_na_token.astype(bool))
        numeric = pd.to_numeric(stripped, errors="coerce")
        if stripped.notna().any() and numeric.notna().sum() == stripped.notna().sum():
            frame[col] = numeric
        else:
            frame[col] = stripped

    frame = frame.dropna(how="all").reset_index(drop=True)
    if frame.empty or frame.shape[1] == 0:
        raise AnalysisError("The dataset has no data rows after removing empty rows and columns.")
    return frame


def load_dataset(raw: bytes, filename: str, sheet: str | None = None) -> dict[str, Any]:
    """Parse an uploaded file into the dataset record stored in the workspace."""
    if not raw:
        raise AnalysisError("The uploaded file is empty.")
    extension = get_extension(filename)
    sheet_names: list[str] = []
    chosen_sheet = None
    if extension == ".csv":
        frame = read_csv_bytes(raw)
    else:
        frame, chosen_sheet, sheet_names = read_excel_bytes(raw, extension, sheet)

    frame = clean_dataframe(frame)
    return {
        "df": frame,
        "filename": filename,
        "extension": extension,
        "sheet": chosen_sheet,
        "sheet_names": sheet_names,
        # Raw bytes are kept only for multi-sheet workbooks so users can switch sheets.
        "raw": raw if len(sheet_names) > 1 else None,
        "uploaded_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }


# ---------------------------------------------------------------------------
# 5. Dataset inspection
# ---------------------------------------------------------------------------


def to_labels(series: pd.Series) -> pd.Series:
    """String labels for category levels; whole-number floats lose their '.0'."""
    series = series.dropna()
    if is_bool_dtype(series):
        return series.map({True: "True", False: "False"})
    if is_numeric_dtype(series) and len(series) and np.all(np.mod(series.astype(float), 1) == 0):
        return series.astype("int64").astype(str)
    return series.astype(str).str.strip()


def sort_levels(levels) -> list[str]:
    def key(value: str):
        try:
            return (0, float(value), "")
        except ValueError:
            return (1, 0.0, value.lower())

    return sorted(levels, key=key)


def classify_column(series: pd.Series) -> str:
    non_null = series.dropna()
    if is_datetime64_any_dtype(series):
        return "datetime"
    if non_null.nunique() == 2:
        return "binary"
    if is_numeric_dtype(series):
        return "numeric"
    return "categorical"


def summarize_dataset(frame: pd.DataFrame) -> dict[str, Any]:
    n_rows = len(frame)
    columns = []
    for col in frame.columns:
        series = frame[col]
        n_missing = int(series.isna().sum())
        labels = to_labels(series) if not is_datetime64_any_dtype(series) else series.dropna().astype(str)
        unique_levels = sort_levels(labels.unique()) if labels.nunique() <= MAX_OUTCOME_LEVELS else []
        columns.append(
            {
                "name": col,
                "kind": classify_column(series),
                "dtype": str(series.dtype),
                "is_numeric": bool(is_numeric_dtype(series)),
                "n_missing": n_missing,
                "pct_missing": 100.0 * n_missing / n_rows if n_rows else 0.0,
                "n_unique": int(labels.nunique()),
                "levels": unique_levels,
                "examples": ", ".join(list(dict.fromkeys(labels.head(50)))[:3]),
            }
        )

    any_missing = frame.isna().any(axis=1)
    preview_html = frame.head(PREVIEW_ROWS).to_html(
        classes="data-table preview-table", index=False, border=0, na_rep="—", escape=True
    )
    return {
        "n_rows": n_rows,
        "n_cols": frame.shape[1],
        "columns": columns,
        "total_missing_cells": int(frame.isna().sum().sum()),
        "rows_with_missing": int(any_missing.sum()),
        "complete_rows": int((~any_missing).sum()),
        "preview_html": preview_html,
    }


def _name_tokens(name: str) -> list[str]:
    return [t for t in re.split(r"[^a-z0-9]+", name.lower()) if t]


def suggest_mapping(summary: dict[str, Any]) -> dict[str, Any]:
    """Guess the outcome, baseline covariates (Age, Gender, CCI) and ID column."""
    columns = summary["columns"]

    def find(predicate, kinds=None):
        for col in columns:
            if (kinds is None or col["kind"] in kinds) and predicate(col["name"], _name_tokens(col["name"])):
                return col["name"]
        return None

    outcome_hints = ("mortality", "death", "died", "dead", "outcome", "event", "target",
                     "readmission", "readmit", "complication", "status", "label")
    target = find(lambda n, t: any(h in n.lower() for h in outcome_hints), kinds={"binary"})

    covariate_rules = [
        lambda n, t: "age" in t or n.lower().startswith("age"),
        lambda n, t: bool({"gender", "sex"} & set(t)) or n.lower().startswith(("gender", "sex")),
        lambda n, t: "cci" in n.lower() or "charlson" in n.lower(),
    ]
    covariates = []
    for rule in covariate_rules:
        match = find(lambda n, t, rule=rule: rule(n, t) and n != target)
        if match and match not in covariates:
            covariates.append(match)

    id_column = find(lambda n, t: n.lower() in {"id", "mrn"} or (t and t[-1] in {"id", "mrn"}))
    return {"target": target, "covariates": covariates, "id_column": id_column}


def missingness_report(frame: pd.DataFrame, columns: list[str]) -> dict[str, Any]:
    subset = frame[columns]
    missing = subset.isna()
    any_missing = missing.any(axis=1)
    per_column = [
        {
            "name": col,
            "n_missing": int(missing[col].sum()),
            "pct_missing": 100.0 * missing[col].mean() if len(frame) else 0.0,
        }
        for col in columns
    ]
    patterns = []
    if any_missing.any():
        pattern_counts = (
            missing[any_missing]
            .apply(lambda row: ", ".join(c for c in columns if row[c]), axis=1)
            .value_counts()
            .head(10)
        )
        patterns = [
            {"columns": pattern, "n_rows": int(count), "pct": 100.0 * count / len(frame)}
            for pattern, count in pattern_counts.items()
        ]
    return {
        "columns": columns,
        "n_rows": int(len(frame)),
        "rows_with_missing": int(any_missing.sum()),
        "complete_rows": int((~any_missing).sum()),
        "pct_rows_with_missing": 100.0 * any_missing.mean() if len(frame) else 0.0,
        "per_column": per_column,
        "patterns": patterns,
    }


# ---------------------------------------------------------------------------
# 6. Model specification & preprocessing
# ---------------------------------------------------------------------------

MISSING_STRATEGIES = {
    "complete_case": "Complete-case analysis (exclude rows with any missing model value)",
    "report": "Report missingness only (do not fit the model)",
}


@dataclass
class ModelSpec:
    target: str
    covariates: list[str]
    categorical: list[str] = field(default_factory=list)
    event_value: str | None = None
    id_column: str | None = None
    missing_strategy: str = "complete_case"

    @property
    def model_columns(self) -> list[str]:
        return [self.target, *self.covariates]

    @property
    def formula(self) -> str:
        return f"{self.target} ~ " + " + ".join(self.covariates)


@dataclass
class PreparedData:
    y: pd.Series
    X: pd.DataFrame
    row_ids: pd.Series
    event_value: str
    non_event_value: str
    n_input_rows: int
    n_excluded: int
    encodings: list[dict[str, Any]]
    warnings: list[str]


def parse_model_spec(form, frame: pd.DataFrame) -> ModelSpec:
    columns = set(frame.columns)
    target = (form.get("target") or "").strip()
    if not target:
        raise AnalysisError("Select the outcome (target) column.")
    if target not in columns:
        raise AnalysisError(f"Outcome column '{target}' was not found in the dataset.")

    selected = [c for c in form.getlist("covariates") if c]
    unknown = [c for c in selected if c not in columns]
    if unknown:
        raise AnalysisError(f"Unknown covariate column(s): {', '.join(unknown)}.")
    covariates = [c for c in frame.columns if c in selected]
    if not covariates:
        raise AnalysisError("Select at least one covariate (e.g. Age, Gender, CCI Score).")
    if target in covariates:
        raise AnalysisError("The outcome column cannot also be used as a covariate.")

    id_column = form.get("id_column") or None
    if id_column and id_column not in columns:
        raise AnalysisError(f"ID column '{id_column}' was not found in the dataset.")
    if id_column and id_column in [target, *covariates]:
        raise AnalysisError("The ID column cannot be used in the model.")

    strategy = form.get("missing_strategy") or "complete_case"
    if strategy not in MISSING_STRATEGIES:
        raise AnalysisError("Unknown missing-data option.")

    return ModelSpec(
        target=target,
        covariates=covariates,
        categorical=[c for c in form.getlist("categorical") if c in covariates],
        event_value=(form.get("event_value") or "").strip() or None,
        id_column=id_column,
        missing_strategy=strategy,
    )


def default_event_value(levels: list[str]) -> str:
    preferred = ("1", "true", "yes", "y", "event", "dead", "died", "deceased", "positive")
    for level in levels:
        if level.lower() in preferred:
            return level
    return levels[-1]


def encode_target(series: pd.Series, event_value: str | None) -> tuple[pd.Series, str, str]:
    labels = to_labels(series)
    levels = sort_levels(labels.unique())
    if len(levels) != 2:
        shown = ", ".join(levels[:6]) + ("…" if len(levels) > 6 else "")
        raise AnalysisError(
            f"The outcome '{series.name}' must be binary (exactly two distinct values) in the "
            f"analysed rows; found {len(levels)}: {shown}."
        )
    if event_value is None:
        event_value = default_event_value(levels)
    elif event_value not in levels:
        raise AnalysisError(f"Event value '{event_value}' does not occur in '{series.name}'.")
    non_event = next(level for level in levels if level != event_value)
    return (labels == event_value).astype(int).rename(series.name), event_value, non_event


def encode_covariate(series: pd.Series, force_categorical: bool) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Numeric columns enter as-is; categorical ones become treatment-coded
    dummies with the first (sorted) level as the reference."""
    name = series.name
    if is_datetime64_any_dtype(series):
        raise AnalysisError(f"Covariate '{name}' is a date/time column; derive a numeric variable first.")

    if not force_categorical and (is_numeric_dtype(series) or is_bool_dtype(series)):
        return series.astype(float).to_frame(name), {"column": name, "type": "numeric"}

    labels = to_labels(series)
    levels = sort_levels(labels.unique())
    if len(levels) < 2:
        raise AnalysisError(f"Covariate '{name}' has a single value in the analysed rows and cannot be estimated.")
    if len(levels) > MAX_CATEGORICAL_LEVELS:
        raise AnalysisError(
            f"Covariate '{name}' has {len(levels)} categories (max {MAX_CATEGORICAL_LEVELS}). "
            "Is it an identifier or free-text column?"
        )
    reference = levels[0]
    dummies = pd.DataFrame(
        {f"{name}[T.{level}]": (labels == level).astype(float) for level in levels[1:]},
        index=series.index,
    )
    return dummies, {"column": name, "type": "categorical", "reference": reference, "levels": levels}


def prepare_model_data(frame: pd.DataFrame, spec: ModelSpec) -> PreparedData:
    """Complete-case filter, encode outcome/covariates and validate the design matrix."""
    n_input = len(frame)
    complete = frame[spec.model_columns].notna().all(axis=1)
    data = frame.loc[complete]
    if data.empty:
        raise AnalysisError("No rows remain after excluding rows with missing values in the selected columns.")

    y, event_value, non_event = encode_target(data[spec.target], spec.event_value)

    blocks, encodings = [], []
    for covariate in spec.covariates:
        block, encoding = encode_covariate(data[covariate], covariate in spec.categorical)
        blocks.append(block)
        encodings.append(encoding)
    X = sm.add_constant(pd.concat(blocks, axis=1), prepend=True, has_constant="add")
    X = X.rename(columns={"const": "Intercept"})

    model_warnings = validate_design(X, y)
    row_ids = data[spec.id_column] if spec.id_column else pd.Series(data.index + 1, index=data.index)
    return PreparedData(
        y=y,
        X=X,
        row_ids=row_ids.rename(spec.id_column or "Row"),
        event_value=event_value,
        non_event_value=non_event,
        n_input_rows=n_input,
        n_excluded=int((~complete).sum()),
        encodings=encodings,
        warnings=model_warnings,
    )


def validate_design(X: pd.DataFrame, y: pd.Series) -> list[str]:
    n_events = int(y.sum())
    n_non_events = int(len(y) - n_events)
    if n_events == 0 or n_non_events == 0:
        raise AnalysisError("The outcome has only one class in the analysed rows; both events and non-events are required.")

    n_params = X.shape[1]
    if len(y) <= n_params:
        raise AnalysisError(f"Too few rows ({len(y)}) to estimate {n_params} parameters.")

    for col in X.columns.drop("Intercept"):
        if X[col].nunique() <= 1:
            raise AnalysisError(f"Predictor '{col}' is constant in the analysed rows and cannot be estimated.")

    if np.linalg.matrix_rank(X.to_numpy(dtype=float)) < n_params:
        raise AnalysisError(
            "The covariates are perfectly collinear (one is a linear combination of others). Remove redundant covariates."
        )

    model_warnings = []
    events_per_variable = min(n_events, n_non_events) / (n_params - 1)
    if events_per_variable < MIN_EVENTS_PER_VARIABLE:
        model_warnings.append(
            f"Low events per variable (EPV = {events_per_variable:.1f} < {MIN_EVENTS_PER_VARIABLE}). "
            "Estimates may be unstable or biased; interpret with caution."
        )
    return model_warnings


# ---------------------------------------------------------------------------
# 7. Model fitting & metrics
# ---------------------------------------------------------------------------


def fit_logistic_regression(y: pd.Series, X: pd.DataFrame) -> tuple[Any, list[str]]:
    """Fit statsmodels Logit by maximum likelihood, collecting fit warnings."""
    relevant = (ConvergenceWarning, HessianInversionWarning, PerfectSeparationWarning, RuntimeWarning)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        try:
            result = sm.Logit(y, X).fit(disp=False, maxiter=LOGIT_MAX_ITER)
        except PerfectSeparationError as exc:
            raise AnalysisError(
                "Perfect separation detected: a predictor perfectly predicts the outcome, so the MLE does not exist."
            ) from exc
        except np.linalg.LinAlgError as exc:
            raise AnalysisError(
                "The model could not be estimated (singular matrix). Check for collinear or near-constant covariates."
            ) from exc

    fit_warnings = list(dict.fromkeys(
        str(w.message).strip().splitlines()[0] for w in caught if issubclass(w.category, relevant)
    ))
    if not result.mle_retvals.get("converged", True):
        fit_warnings.append(f"The optimiser did not converge within {LOGIT_MAX_ITER} iterations.")
    if not np.all(np.isfinite(result.bse)):
        fit_warnings.append("Some standard errors are not finite, which suggests (quasi-)separation.")
    return result, fit_warnings


def predictor_label(term: str, encodings: list[dict[str, Any]]) -> str:
    for encoding in encodings:
        prefix = f"{encoding['column']}[T."
        if encoding["type"] == "categorical" and term.startswith(prefix) and term.endswith("]"):
            level = term[len(prefix):-1]
            return f"{encoding['column']}: {level} vs {encoding['reference']}"
    return term


def odds_ratio_table(result, encodings: list[dict[str, Any]]) -> pd.DataFrame:
    conf_int = result.conf_int(alpha=SIGNIFICANCE_LEVEL)
    with np.errstate(over="ignore"):
        table = pd.DataFrame(
            {
                "Term": result.params.index,
                "Predictor": [predictor_label(t, encodings) for t in result.params.index],
                "Coefficient (β)": result.params.values,
                "Std. Error": result.bse.values,
                "z": result.tvalues.values,
                "Adjusted OR": np.exp(result.params.values),
                "95% CI Lower": np.exp(conf_int[0].values),
                "95% CI Upper": np.exp(conf_int[1].values),
                "p-value": result.pvalues.values,
            }
        )
    return table.reset_index(drop=True)


def hanley_mcneil_ci(auc: float, n_events: int, n_non_events: int, z: float = 1.959964) -> tuple[float, float]:
    """95% CI for the AUROC using the Hanley & McNeil (1982) standard error."""
    q1 = auc / (2 - auc)
    q2 = 2 * auc**2 / (1 + auc)
    variance = (
        auc * (1 - auc) + (n_events - 1) * (q1 - auc**2) + (n_non_events - 1) * (q2 - auc**2)
    ) / (n_events * n_non_events)
    se = float(np.sqrt(max(variance, 0.0)))
    return max(0.0, auc - z * se), min(1.0, auc + z * se)


def discrimination_metrics(y: pd.Series, probabilities: np.ndarray) -> dict[str, Any]:
    auc = float(roc_auc_score(y, probabilities))
    fpr, tpr, thresholds = roc_curve(y, probabilities)
    n_events = int(y.sum())
    ci_low, ci_high = hanley_mcneil_ci(auc, n_events, len(y) - n_events)

    youden = tpr - fpr
    best = int(np.argmax(youden))
    roc = pd.DataFrame(
        {
            "Threshold": np.minimum(thresholds, 1.0),
            "FPR (1 - Specificity)": fpr,
            "TPR (Sensitivity)": tpr,
        }
    )
    return {
        "auroc": auc,
        "auroc_ci": (ci_low, ci_high),
        "brier": float(brier_score_loss(y, probabilities)),
        "roc": roc,
        "youden": {
            "threshold": float(min(thresholds[best], 1.0)),
            "sensitivity": float(tpr[best]),
            "specificity": float(1 - fpr[best]),
            "fpr": float(fpr[best]),
            "j": float(youden[best]),
        },
    }


def run_model1(frame: pd.DataFrame, spec: ModelSpec, source: dict[str, Any]) -> dict[str, Any]:
    """End-to-end Model 1 pipeline: preprocess → fit → metrics."""
    prepared = prepare_model_data(frame, spec)
    result, fit_warnings = fit_logistic_regression(prepared.y, prepared.X)

    probabilities = np.asarray(result.predict(prepared.X))
    discrimination = discrimination_metrics(prepared.y, probabilities)
    n = int(result.nobs)
    n_events = int(prepared.y.sum())

    predictions = pd.DataFrame(
        {
            prepared.row_ids.name: prepared.row_ids.values,
            "Observed": prepared.y.values,
            "Predicted probability": probabilities,
            "Linear predictor (logit)": np.asarray(result.fittedvalues),
        }
    )
    summary_text = result.summary2(alpha=SIGNIFICANCE_LEVEL).as_text()

    return {
        "spec": asdict(spec),
        "formula": spec.formula,
        "source": {k: source.get(k) for k in ("filename", "sheet")},
        "fitted_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "event_value": prepared.event_value,
        "non_event_value": prepared.non_event_value,
        "n_input_rows": prepared.n_input_rows,
        "n_excluded": prepared.n_excluded,
        "n": n,
        "n_events": n_events,
        "n_non_events": n - n_events,
        "event_rate": n_events / n,
        "ll1": float(result.llf),
        "df1": int(result.df_model),
        "n_params": int(len(result.params)),
        "ll_null": float(result.llnull),
        "lr_chi2": float(result.llr),
        "lr_pvalue": float(result.llr_pvalue),
        "pseudo_r2": float(result.prsquared),
        "aic": float(result.aic),
        "bic": float(result.bic),
        "converged": bool(result.mle_retvals.get("converged", True)),
        "iterations": int(result.mle_retvals.get("iterations", 0)),
        "auroc": discrimination["auroc"],
        "auroc_ci": discrimination["auroc_ci"],
        "brier": discrimination["brier"],
        "youden": discrimination["youden"],
        "roc": discrimination["roc"],
        "or_table": odds_ratio_table(result, prepared.encodings),
        "predictions": predictions,
        "encodings": prepared.encodings,
        "warnings": prepared.warnings + fit_warnings,
        "summary_text": summary_text,
    }


# ---------------------------------------------------------------------------
# 8. Presentation (tables & plots)
# ---------------------------------------------------------------------------


def format_number(value: Any, digits: int = 3) -> str:
    if value is None:
        return "—"
    try:
        value = float(value)
    except (TypeError, ValueError):
        return str(value)
    if np.isnan(value):
        return "—"
    if np.isinf(value):
        return "∞" if value > 0 else "−∞"
    if abs(value) >= 1e5 or (0 < abs(value) < 10 ** -digits):
        return f"{value:.{digits}e}"
    return f"{value:,.{digits}f}"


def format_p_value(value: Any) -> str:
    try:
        value = float(value)
    except (TypeError, ValueError):
        return "—"
    if np.isnan(value):
        return "—"
    return "< 0.001" if value < 0.001 else f"{value:.3f}"


def styled_odds_ratio_html(or_table: pd.DataFrame) -> str:
    """Adjusted OR table (intercept omitted) as a pandas Styler, bolding p < 0.05."""
    display = or_table.loc[
        or_table["Term"] != "Intercept",
        ["Predictor", "Adjusted OR", "95% CI Lower", "95% CI Upper", "p-value"],
    ].reset_index(drop=True)
    display["Predictor"] = display["Predictor"].map(html.escape)

    def bold_significant(row: pd.Series) -> list[str]:
        significant = pd.notna(row["p-value"]) and row["p-value"] < SIGNIFICANCE_LEVEL
        style = "font-weight: 700; background-color: #eef2ff;" if significant else ""
        return [style] * len(row)

    styler = (
        display.style.apply(bold_significant, axis=1)
        .format({
            "Adjusted OR": format_number,
            "95% CI Lower": format_number,
            "95% CI Upper": format_number,
            "p-value": format_p_value,
        })
        .hide(axis="index")
        .set_table_attributes('class="data-table or-table"')
    )
    return styler.to_html()


def figure_to_dict(fig: go.Figure) -> dict[str, Any]:
    """Plotly figure as a JSON-safe dict, minus the bulky default theme."""
    figure = json.loads(fig.to_json())
    figure["layout"].pop("template", None)
    return figure


_PLOT_FONT = dict(family="Inter, system-ui, -apple-system, Segoe UI, sans-serif", size=13, color="#1f2937")


def roc_figure(results: dict[str, Any]) -> dict[str, Any]:
    roc = results["roc"]
    youden = results["youden"]
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=[0, 1], y=[0, 1], mode="lines", name="Chance (AUC = 0.5)",
            line=dict(color="#9ca3af", dash="dash", width=1.5), hoverinfo="skip",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=roc["FPR (1 - Specificity)"], y=roc["TPR (Sensitivity)"],
            customdata=roc["Threshold"], mode="lines",
            name=f"Model 1 (AUC = {results['auroc']:.3f})",
            line=dict(color="#4f46e5", width=3, shape="hv"),
            fill="tozeroy", fillcolor="rgba(79, 70, 229, 0.08)",
            hovertemplate=(
                "1 − Specificity: %{x:.3f}<br>Sensitivity: %{y:.3f}"
                "<br>Threshold: %{customdata:.3f}<extra></extra>"
            ),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=[youden["fpr"]], y=[youden["sensitivity"]], mode="markers",
            name=f"Youden optimum (p ≥ {youden['threshold']:.3f})",
            marker=dict(color="#f59e0b", size=12, line=dict(color="white", width=2)),
            hovertemplate=(
                "Youden J = %{customdata:.3f}<br>Sensitivity: %{y:.3f}"
                "<br>Specificity: %{text}<extra></extra>"
            ),
            customdata=[youden["j"]], text=[f"{youden['specificity']:.3f}"],
        )
    )
    fig.update_layout(
        font=_PLOT_FONT, margin=dict(l=60, r=20, t=20, b=55), height=460,
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="white",
        legend=dict(x=0.99, y=0.02, xanchor="right", yanchor="bottom", font=dict(size=11),
                    bgcolor="rgba(255,255,255,0.9)", bordercolor="#e5e7eb", borderwidth=1),
        xaxis=dict(title="1 − Specificity (False Positive Rate)", range=[-0.01, 1.01],
                   gridcolor="#f1f5f9", zeroline=False, constrain="domain"),
        yaxis=dict(title="Sensitivity (True Positive Rate)", range=[-0.01, 1.01],
                   gridcolor="#f1f5f9", zeroline=False, scaleanchor="x", scaleratio=1),
        hovermode="closest",
    )
    return figure_to_dict(fig)


def forest_figure(results: dict[str, Any]) -> dict[str, Any] | None:
    table = results["or_table"]
    table = table[(table["Term"] != "Intercept")]
    finite = np.isfinite(table[["Adjusted OR", "95% CI Lower", "95% CI Upper"]]).all(axis=1)
    finite &= (table[["Adjusted OR", "95% CI Lower", "95% CI Upper"]] > 0).all(axis=1)
    table = table[finite].iloc[::-1]
    if table.empty:
        return None

    significant = table["p-value"] < SIGNIFICANCE_LEVEL
    fig = go.Figure(
        go.Scatter(
            x=table["Adjusted OR"], y=table["Predictor"], mode="markers",
            marker=dict(size=11, symbol="square",
                        color=np.where(significant, "#4f46e5", "#94a3b8").tolist()),
            error_x=dict(
                type="data", symmetric=False,
                array=(table["95% CI Upper"] - table["Adjusted OR"]).tolist(),
                arrayminus=(table["Adjusted OR"] - table["95% CI Lower"]).tolist(),
                color="#64748b", thickness=1.6, width=5,
            ),
            customdata=np.column_stack([table["95% CI Lower"], table["95% CI Upper"], table["p-value"]]),
            hovertemplate=(
                "<b>%{y}</b><br>aOR = %{x:.3f}<br>95% CI %{customdata[0]:.3f} – %{customdata[1]:.3f}"
                "<br>p = %{customdata[2]:.4f}<extra></extra>"
            ),
        )
    )
    fig.add_vline(x=1, line=dict(color="#ef4444", dash="dot", width=1.5))
    fig.update_layout(
        font=_PLOT_FONT, height=max(320, 70 + 48 * len(table)),
        margin=dict(l=10, r=20, t=20, b=55), paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="white",
        xaxis=dict(title="Adjusted odds ratio (log scale, 95% CI)", type="log", gridcolor="#f1f5f9"),
        yaxis=dict(automargin=True, gridcolor="#f8fafc"), showlegend=False,
    )
    return figure_to_dict(fig)


def build_results_view(results: dict[str, Any]) -> dict[str, Any]:
    return {
        "or_table_html": styled_odds_ratio_html(results["or_table"]),
        "figures": {"roc": roc_figure(results), "forest": forest_figure(results)},
    }


# ---------------------------------------------------------------------------
# 9. Excel export
# ---------------------------------------------------------------------------


def export_summary_rows(results: dict[str, Any]) -> list[tuple[str, Any, str]]:
    spec = results["spec"]
    coefficients = dict(zip(results["or_table"]["Term"], results["or_table"]["Coefficient (β)"].round(10)))
    return [
        ("model", "Stage 2 · Model 1 — Baseline Logistic Regression", "Model identifier"),
        ("generated_at_utc", results["fitted_at"], "Time the model was fitted (UTC)"),
        ("source_file", results["source"]["filename"], "Uploaded dataset"),
        ("source_sheet", results["source"]["sheet"] or "", "Worksheet used (Excel only)"),
        ("formula", results["formula"], "Model formula"),
        ("outcome", spec["target"], "Outcome (dependent) variable"),
        ("event_value", results["event_value"], "Outcome value coded as 1 (event)"),
        ("covariates", ", ".join(spec["covariates"]), "Baseline covariates"),
        ("categorical_covariates", ", ".join(e["column"] for e in results["encodings"] if e["type"] == "categorical"),
         "Covariates dummy-coded (reference = first sorted level)"),
        ("missing_data_handling", spec["missing_strategy"], "Missing-data strategy"),
        ("n_input_rows", results["n_input_rows"], "Rows in the uploaded dataset"),
        ("n_excluded_missing", results["n_excluded"], "Rows excluded for missing model values"),
        ("N", results["n"], "Analysed sample size"),
        ("n_events", results["n_events"], "Number of events (outcome = 1)"),
        ("n_non_events", results["n_non_events"], "Number of non-events (outcome = 0)"),
        ("event_rate", results["event_rate"], "Event rate (proportion)"),
        ("LL1", results["ll1"], "Model 1 log-likelihood — use in LRT: 2 × (LL2 − LL1)"),
        ("df1", results["df1"], "Model 1 degrees of freedom (predictors, excluding intercept) — LRT df = df2 − df1"),
        ("n_parameters", results["n_params"], "Estimated parameters including intercept"),
        ("LL_null", results["ll_null"], "Intercept-only log-likelihood"),
        ("LR_chi2_vs_null", results["lr_chi2"], "Likelihood-ratio χ² vs intercept-only model"),
        ("LR_pvalue_vs_null", results["lr_pvalue"], "p-value of the LR test vs intercept-only model"),
        ("McFadden_pseudo_R2", results["pseudo_r2"], "McFadden pseudo R²"),
        ("AIC", results["aic"], "Akaike information criterion"),
        ("BIC", results["bic"], "Bayesian information criterion"),
        ("AUROC", results["auroc"], "Area under the ROC curve (apparent) — use for ΔAUC = AUC2 − AUC1"),
        ("AUROC_CI_lower", results["auroc_ci"][0], "95% CI lower (Hanley–McNeil)"),
        ("AUROC_CI_upper", results["auroc_ci"][1], "95% CI upper (Hanley–McNeil)"),
        ("Brier_score", results["brier"], "Mean squared error of predicted probabilities"),
        ("youden_threshold", results["youden"]["threshold"], "Probability cut-off maximising Youden's J"),
        ("converged", results["converged"], "Optimiser convergence"),
        ("iterations", results["iterations"], "Newton iterations used"),
        ("coefficients_json", json.dumps(coefficients), "Coefficient dictionary {term: β} (JSON)"),
    ]


EXPORT_README = [
    ("How to use this file in Model 2", ""),
    ("1. Likelihood Ratio Test", "LR = 2 × (LL2 − LL1); df = df2 − df1; p = 1 − χ²_cdf(LR, df). Read LL1 and df1 from Model1_Summary."),
    ("2. ΔAUC", "ΔAUC = AUROC2 − AUROC1. For a paired DeLong test, join Model1_Predictions to Model 2 predictions on the ID column."),
    ("3. Same analysis sample", "The LRT is only valid for nested models fitted on identical rows. Use the IDs in Model1_Predictions to align samples."),
    ("Loading in Python", "pd.read_excel(path, sheet_name='Model1_Summary', index_col='Metric')['Value']"),
]


def build_export_workbook(results: dict[str, Any]) -> io.BytesIO:
    summary = pd.DataFrame(export_summary_rows(results), columns=["Metric", "Value", "Description"])
    coefficients = results["or_table"].copy()
    coefficients["Significant (p < 0.05)"] = coefficients["p-value"] < SIGNIFICANCE_LEVEL
    sheets = {
        "Model1_Summary": summary,
        "Coefficients": coefficients,
        "Model1_Predictions": results["predictions"],
        "ROC_Curve": results["roc"],
        "README": pd.DataFrame(EXPORT_README, columns=["Topic", "Details"]),
    }

    buffer = io.BytesIO()
    with pd.ExcelWriter(buffer, engine="openpyxl") as writer:
        for name, frame in sheets.items():
            frame.to_excel(writer, sheet_name=name, index=False)
            _format_worksheet(writer.sheets[name], frame)
    buffer.seek(0)
    return buffer


def _format_worksheet(worksheet, frame: pd.DataFrame) -> None:
    from openpyxl.styles import Font, PatternFill

    header_fill = PatternFill("solid", fgColor="E0E7FF")
    for cell in worksheet[1]:
        cell.font = Font(bold=True)
        cell.fill = header_fill
    worksheet.freeze_panes = "A2"
    for idx, col in enumerate(frame.columns, start=1):
        values = [str(col)] + [str(v) for v in frame[col].head(200)]
        width = min(max(len(v) for v in values) + 2, 80)
        worksheet.column_dimensions[worksheet.cell(row=1, column=idx).column_letter].width = width


# ---------------------------------------------------------------------------
# 10. Routes & error handlers
# ---------------------------------------------------------------------------

app.add_template_filter(format_number, "num")
app.add_template_filter(format_p_value, "pval")


@app.context_processor
def inject_globals():
    return {"retention_hours": WORKSPACE_RETENTION_HOURS}


@app.before_request
def block_cross_site_writes():
    if request.method in {"POST", "PUT", "PATCH", "DELETE"}:
        fetch_site = request.headers.get("Sec-Fetch-Site")
        if fetch_site and fetch_site not in {"same-origin", "none"}:
            abort(403, description="Cross-site requests are not allowed.")


def _store_dataset(dataset: dict[str, Any]) -> None:
    purge_stale_workspaces()
    save_object("dataset", dataset)
    delete_object("results")
    delete_object("missingness")
    session.pop("form_state", None)


@app.get("/")
def index():
    dataset = load_object("dataset")
    context: dict[str, Any] = {
        "dataset": dataset,
        "max_upload_mb": MAX_UPLOAD_MB,
        "allowed_extensions": sorted(ALLOWED_EXTENSIONS),
        "strategies": MISSING_STRATEGIES,
        "significance": SIGNIFICANCE_LEVEL,
    }
    if dataset is not None:
        summary = summarize_dataset(dataset["df"])
        context["summary"] = summary
        context["form_state"] = session.get("form_state") or {
            **suggest_mapping(summary), "categorical": [], "event_value": None,
            "missing_strategy": "complete_case",
        }
        results = load_object("results")
        if results is not None:
            try:
                context["results"] = results
                context["view"] = build_results_view(results)
            except Exception:
                logger.exception("Could not render stored results")
                delete_object("results")
                context.pop("results", None)
                flash("Previous results could not be displayed. Please re-run the model.", "error")
        context["missingness"] = load_object("missingness")
    return render_template("index.html", **context)


@app.post("/upload")
def upload():
    file = request.files.get("dataset")
    if file is None or not file.filename:
        flash("Choose a .xlsx, .xls or .csv file to upload.", "error")
        return redirect(url_for("index"))
    filename = secure_filename(file.filename) or "dataset"
    try:
        get_extension(file.filename)
        dataset = load_dataset(file.read(), filename)
    except AnalysisError as exc:
        flash(str(exc), "error")
        return redirect(url_for("index"))
    except Exception:
        logger.exception("Unexpected error loading %s", filename)
        flash("Unexpected error while reading the file. Check that it is a valid spreadsheet.", "error")
        return redirect(url_for("index"))

    _store_dataset(dataset)
    frame = dataset["df"]
    flash(f"Loaded {filename}: {len(frame):,} rows × {frame.shape[1]} columns.", "success")
    return redirect(url_for("index", _anchor="inspect"))


@app.post("/sample")
def load_sample():
    try:
        dataset = load_dataset(SAMPLE_DATASET.read_bytes(), SAMPLE_DATASET.name)
    except (OSError, AnalysisError):
        logger.exception("Sample dataset unavailable")
        flash("The sample dataset is unavailable.", "error")
        return redirect(url_for("index"))
    _store_dataset(dataset)
    flash("Loaded the sample master patient dataset.", "success")
    return redirect(url_for("index", _anchor="inspect"))


@app.post("/sheet")
def change_sheet():
    dataset = load_object("dataset")
    sheet = request.form.get("sheet")
    if not dataset or not dataset.get("raw") or sheet not in dataset.get("sheet_names", []):
        flash("Could not switch worksheet. Please re-upload the file.", "error")
        return redirect(url_for("index"))
    try:
        updated = load_dataset(dataset["raw"], dataset["filename"], sheet)
    except AnalysisError as exc:
        flash(f"Worksheet '{sheet}': {exc}", "error")
        return redirect(url_for("index", _anchor="inspect"))
    _store_dataset(updated)
    flash(f"Switched to worksheet '{sheet}'.", "success")
    return redirect(url_for("index", _anchor="inspect"))


@app.get("/api/missingness")
def api_missingness():
    dataset = load_object("dataset")
    if dataset is None:
        return jsonify(error="No dataset loaded."), 404
    frame = dataset["df"]
    columns = [c for c in request.args.getlist("col") if c in frame.columns]
    if not columns:
        return jsonify(n_rows=len(frame), rows_with_missing=0, per_column=[])
    report = missingness_report(frame, list(dict.fromkeys(columns)))
    return jsonify(
        n_rows=report["n_rows"],
        rows_with_missing=report["rows_with_missing"],
        pct_rows_with_missing=report["pct_rows_with_missing"],
        per_column=[c for c in report["per_column"] if c["n_missing"]],
    )


@app.post("/analyze")
def analyze():
    dataset = load_object("dataset")
    if dataset is None:
        flash("Upload a dataset first.", "error")
        return redirect(url_for("index"))
    frame = dataset["df"]

    session["form_state"] = {
        "target": request.form.get("target"),
        "covariates": request.form.getlist("covariates"),
        "categorical": request.form.getlist("categorical"),
        "event_value": request.form.get("event_value"),
        "id_column": request.form.get("id_column"),
        "missing_strategy": request.form.get("missing_strategy") or "complete_case",
    }

    try:
        spec = parse_model_spec(request.form, frame)
        report = missingness_report(frame, spec.model_columns)
        if spec.missing_strategy == "report":
            save_object("missingness", report)
            delete_object("results")
            flash("Missingness report generated. Choose complete-case analysis to fit Model 1.", "info")
            return redirect(url_for("index", _anchor="missingness"))

        results = run_model1(frame, spec, dataset)
    except AnalysisError as exc:
        flash(str(exc), "error")
        return redirect(url_for("index", _anchor="specify"))
    except Exception:
        logger.exception("Model 1 fitting failed")
        flash("An unexpected error occurred while fitting the model. Check the selected columns and try again.", "error")
        return redirect(url_for("index", _anchor="specify"))

    save_object("results", results)
    save_object("missingness", report if report["rows_with_missing"] else None)
    if results["n_excluded"]:
        flash(
            f"Complete-case analysis: excluded {results['n_excluded']:,} of {results['n_input_rows']:,} rows "
            "with missing values in the model columns.",
            "warning",
        )
    return redirect(url_for("index", _anchor="results"))


@app.get("/export")
def export():
    results = load_object("results")
    if results is None:
        flash("Run Model 1 before exporting.", "error")
        return redirect(url_for("index"))
    try:
        workbook = build_export_workbook(results)
    except Exception:
        logger.exception("Export failed")
        flash("Could not build the Excel export.", "error")
        return redirect(url_for("index", _anchor="results"))
    stem = Path(results["source"]["filename"] or "dataset").stem
    filename = f"model1_baseline_{secure_filename(stem) or 'dataset'}_{datetime.now():%Y%m%d_%H%M}.xlsx"
    return send_file(
        workbook,
        as_attachment=True,
        download_name=filename,
        mimetype="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    )


@app.post("/reset")
def reset():
    for name in ("dataset", "results", "missingness"):
        delete_object(name)
    session.clear()
    flash("Workspace cleared.", "info")
    return redirect(url_for("index"))


@app.get("/vendor/plotly.min.js")
def plotly_js():
    return send_file(PLOTLY_JS, mimetype="application/javascript", max_age=7 * 24 * 3600)


@app.get("/healthz")
def healthz():
    return jsonify(status="ok")


@app.errorhandler(RequestEntityTooLarge)
def file_too_large(_exc):
    flash(f"File is too large. The maximum upload size is {MAX_UPLOAD_MB} MB.", "error")
    return redirect(url_for("index"))


@app.errorhandler(HTTPException)
def http_error(exc: HTTPException):
    return render_template("error.html", code=exc.code, title=exc.name, message=exc.description), exc.code


@app.errorhandler(Exception)
def unhandled_error(exc: Exception):
    logger.exception("Unhandled error: %s", exc)
    return (
        render_template("error.html", code=500, title="Something went wrong",
                        message="An unexpected error occurred. Please try again."),
        500,
    )


if __name__ == "__main__":
    app.run(host=os.environ.get("HOST", "127.0.0.1"), port=int(os.environ.get("PORT", "5051")),
            debug=os.environ.get("FLASK_DEBUG") == "1")
