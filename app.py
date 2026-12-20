"""
Stage 2 · Hierarchical Logistic Regression web application.

Researchers upload one master patient dataset (.xlsx / .xls / .csv), choose the
outcome, baseline confounders (Model 1) and phenotype cluster variables with a
reference cluster for each (added in Model 2). Both models are fitted on the
same complete-case rows with statsmodels, then compared with a Likelihood Ratio
Test (LRT) and the gain in discrimination (ΔAUC).

The module is organised top-to-bottom as:

    1. Configuration & app setup
    2. Errors
    3. Per-session workspace storage
    4. File loading & cleaning
    5. Dataset inspection
    6. Model specification & preprocessing
    7. Model fitting, metrics & model comparison
    8. Presentation (comparison table & plots)
    9. Exports (summary CSV & full Excel workbook)
   10. Routes & error handlers

Run locally:  flask --app app run --port 5051 --debug
Production:   gunicorn --workers 2 --bind 0.0.0.0:8000 app:app
"""

from __future__ import annotations

import csv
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
from scipy import stats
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
SAMPLE_DATASET = BASE_DIR / "sample_data" / "stage2_cohort.csv"
PLOTLY_JS = Path(plotly.__file__).parent / "package_data" / "plotly.min.js"

ALLOWED_EXTENSIONS = {".csv", ".xlsx", ".xls"}
MAX_UPLOAD_MB = int(os.environ.get("MAX_UPLOAD_MB", "50"))
WORKSPACE_RETENTION_HOURS = 24

PREVIEW_ROWS = 5
SIGNIFICANCE_LEVEL = 0.05
MIN_EVENTS_PER_VARIABLE = 10
MAX_CATEGORY_LEVELS = 25
LOGIT_MAX_ITER = 200
RESULTS_VERSION = 2

NA_TOKENS = {"", "na", "n/a", "nan", "null", "none", "missing", "."}

logging.basicConfig(
    level=os.environ.get("LOG_LEVEL", "INFO"),
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)
logger = logging.getLogger("stage2")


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
    WORKSPACE_DIR=BASE_DIR / "uploads",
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
        n_unique = int(labels.nunique())
        listed = n_unique <= MAX_CATEGORY_LEVELS
        counts = labels.value_counts() if listed else pd.Series(dtype=int)
        columns.append(
            {
                "name": col,
                "kind": classify_column(series),
                "dtype": str(series.dtype),
                "is_numeric": bool(is_numeric_dtype(series)),
                "n_missing": n_missing,
                "pct_missing": 100.0 * n_missing / n_rows if n_rows else 0.0,
                "n_unique": n_unique,
                "levels": sort_levels(counts.index) if listed else [],
                "level_counts": {str(k): int(v) for k, v in counts.items()},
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
    """Guess the outcome, baseline confounders, phenotype clusters and ID column from names."""
    columns = summary["columns"]

    def find_all(predicate, kinds=None) -> list[str]:
        return [
            col["name"] for col in columns
            if (kinds is None or col["kind"] in kinds) and predicate(col["name"].lower(), _name_tokens(col["name"]))
        ]

    def find(predicate, kinds=None) -> str | None:
        matches = find_all(predicate, kinds)
        return matches[0] if matches else None

    outcome_hints = ("mortality", "death", "died", "dead", "outcome", "event", "target",
                     "readmission", "readmit", "complication", "status", "label")
    target = find(lambda n, t: any(h in n for h in outcome_hints), kinds={"binary"}) or find(
        lambda n, t: n.endswith("bin"), kinds={"binary"}
    )

    cluster_hints = ("cluster", "phenotype", "dx", "rx", "mpi")
    clusters = [
        name for name in find_all(lambda n, t: any(h in t or n.startswith(h) for h in cluster_hints)
                                  or "cluster" in n or "phenotype" in n)
        if name != target and 2 <= next(c["n_unique"] for c in columns if c["name"] == name) <= MAX_CATEGORY_LEVELS
    ]

    covariate_rules = [
        lambda n, t: "age" in t or n.startswith("age"),
        lambda n, t: bool({"gender", "sex"} & set(t)) or n.startswith(("gender", "sex")),
        lambda n, t: "cci" in n or "charlson" in n,
    ]
    covariates = []
    for rule in covariate_rules:
        match = find(lambda n, t, rule=rule: rule(n, t))
        if match and match != target and match not in clusters and match not in covariates:
            covariates.append(match)

    id_column = find(lambda n, t: n in {"id", "mrn"} or (bool(t) and t[-1] in {"id", "mrn"}))
    return {"target": target, "covariates": covariates, "clusters": clusters, "id_column": id_column}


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
    "report": "Report missingness only (do not fit the models)",
}
REFERENCE_FIELD_PREFIX = "ref::"


@dataclass
class ModelSpec:
    target: str
    covariates: list[str]
    clusters: list[str]
    cluster_refs: dict[str, str]
    categorical: list[str] = field(default_factory=list)
    event_value: str | None = None
    id_column: str | None = None
    missing_strategy: str = "complete_case"

    @property
    def model_columns(self) -> list[str]:
        return [self.target, *self.covariates, *self.clusters]

    @property
    def formula_model1(self) -> str:
        return f"{self.target} ~ " + " + ".join(self.covariates)

    @property
    def formula_model2(self) -> str:
        terms = [f"C({c}, ref={self.cluster_refs.get(c)})" for c in self.clusters]
        return f"{self.formula_model1} + " + " + ".join(terms)


@dataclass
class PreparedData:
    y: pd.Series
    X1: pd.DataFrame
    X2: pd.DataFrame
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
        raise AnalysisError("Select the dependent (outcome) variable.")
    if target not in columns:
        raise AnalysisError(f"Outcome column '{target}' was not found in the dataset.")

    def selected(field_name: str, label: str) -> list[str]:
        values = [c for c in form.getlist(field_name) if c]
        unknown = [c for c in values if c not in columns]
        if unknown:
            raise AnalysisError(f"Unknown {label} column(s): {', '.join(unknown)}.")
        return [c for c in frame.columns if c in values]

    covariates = selected("covariates", "baseline confounder")
    clusters = selected("clusters", "cluster")
    if not covariates:
        raise AnalysisError("Select at least one baseline confounder for Model 1.")
    if not clusters:
        raise AnalysisError("Select at least one phenotype cluster variable for Model 2.")
    if target in covariates or target in clusters:
        raise AnalysisError("The outcome cannot also be used as a predictor.")
    overlap = set(covariates) & set(clusters)
    if overlap:
        raise AnalysisError(f"Column(s) {', '.join(sorted(overlap))} cannot be both a confounder and a cluster variable.")

    id_column = form.get("id_column") or None
    if id_column and id_column not in columns:
        raise AnalysisError(f"ID column '{id_column}' was not found in the dataset.")
    if id_column and id_column in [target, *covariates, *clusters]:
        raise AnalysisError("The ID column cannot be used in the models.")

    strategy = form.get("missing_strategy") or "complete_case"
    if strategy not in MISSING_STRATEGIES:
        raise AnalysisError("Unknown missing-data option.")

    return ModelSpec(
        target=target,
        covariates=covariates,
        clusters=clusters,
        cluster_refs={c: (form.get(REFERENCE_FIELD_PREFIX + c) or "").strip() for c in clusters},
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


def _category_levels(series: pd.Series) -> tuple[pd.Series, list[str]]:
    labels = to_labels(series)
    levels = sort_levels(labels.unique())
    if len(levels) < 2:
        raise AnalysisError(f"'{series.name}' has a single value in the analysed rows and cannot be estimated.")
    if len(levels) > MAX_CATEGORY_LEVELS:
        raise AnalysisError(
            f"'{series.name}' has {len(levels)} categories (max {MAX_CATEGORY_LEVELS}). "
            "Is it an identifier or free-text column?"
        )
    return labels, levels


def encode_covariate(series: pd.Series, force_categorical: bool) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Numeric confounders enter as-is; categorical ones are treatment-coded
    with the first (sorted) level as the reference."""
    name = series.name
    if is_datetime64_any_dtype(series):
        raise AnalysisError(f"Covariate '{name}' is a date/time column; derive a numeric variable first.")

    if not force_categorical and (is_numeric_dtype(series) or is_bool_dtype(series)):
        return series.astype(float).to_frame(name), {"column": name, "role": "baseline", "type": "numeric"}

    labels, levels = _category_levels(series)
    reference = levels[0]
    dummies = pd.DataFrame(
        {f"{name}[T.{level}]": (labels == level).astype(float) for level in levels[1:]},
        index=series.index,
    )
    return dummies, {"column": name, "role": "baseline", "type": "categorical", "reference": reference, "levels": levels}


def encode_cluster(series: pd.Series, reference: str | None, y: pd.Series) -> tuple[pd.DataFrame, dict[str, Any]]:
    """One-hot encode a phenotype cluster column with pd.get_dummies(drop_first=False),
    then drop the user-selected reference cluster."""
    name = series.name
    labels, levels = _category_levels(series)
    if not reference:
        reference = levels[0]
    if reference not in levels:
        raise AnalysisError(f"Reference cluster '{reference}' does not occur in '{name}' among the analysed rows.")

    dummies = pd.get_dummies(labels, drop_first=False, dtype=float)
    dummies = dummies[[level for level in levels if level != reference]]
    dummies.columns = [f"{name}[T.{level}]" for level in dummies.columns]

    summary = (
        pd.DataFrame({"level": labels, "event": y.loc[labels.index]})
        .groupby("level")["event"].agg(["size", "sum"])
    )
    level_stats = {
        level: {"n": int(summary.loc[level, "size"]), "events": int(summary.loc[level, "sum"])}
        for level in levels
    }
    return dummies, {
        "column": name, "role": "cluster", "type": "categorical",
        "reference": reference, "levels": levels, "level_stats": level_stats,
    }


def prepare_model_data(frame: pd.DataFrame, spec: ModelSpec) -> PreparedData:
    """Complete-case filter on every model column so both models use identical
    rows (required for the nested LRT), then build the two design matrices."""
    n_input = len(frame)
    complete = frame[spec.model_columns].notna().all(axis=1)
    data = frame.loc[complete]
    if data.empty:
        raise AnalysisError("No rows remain after excluding rows with missing values in the selected columns.")

    y, event_value, non_event = encode_target(data[spec.target], spec.event_value)

    baseline_blocks, encodings = [], []
    for covariate in spec.covariates:
        block, encoding = encode_covariate(data[covariate], covariate in spec.categorical)
        baseline_blocks.append(block)
        encodings.append(encoding)

    cluster_blocks = []
    for cluster in spec.clusters:
        block, encoding = encode_cluster(data[cluster], spec.cluster_refs.get(cluster), y)
        cluster_blocks.append(block)
        encodings.append(encoding)

    X1 = sm.add_constant(pd.concat(baseline_blocks, axis=1), prepend=True, has_constant="add")
    X1 = X1.rename(columns={"const": "Intercept"})
    X2 = pd.concat([X1, *cluster_blocks], axis=1)

    model_warnings = validate_design(X2, y)
    for encoding in encodings:
        for level, stats_ in encoding.get("level_stats", {}).items():
            if stats_["events"] in (0, stats_["n"]):
                model_warnings.append(
                    f"{encoding['column']} = {level} has {'no' if stats_['events'] == 0 else 'only'} events "
                    f"(n = {stats_['n']}); its odds ratio is not reliably estimable (separation)."
                )

    row_ids = data[spec.id_column] if spec.id_column else pd.Series(data.index + 1, index=data.index)
    return PreparedData(
        y=y, X1=X1, X2=X2,
        row_ids=row_ids.rename(spec.id_column or "Row"),
        event_value=event_value, non_event_value=non_event,
        n_input_rows=n_input, n_excluded=int((~complete).sum()),
        encodings=encodings, warnings=model_warnings,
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
            "The predictors are perfectly collinear (e.g. two cluster columns encode the same grouping, "
            "or a confounder is a linear combination of others). Remove redundant variables."
        )

    model_warnings = []
    events_per_variable = min(n_events, n_non_events) / (n_params - 1)
    if events_per_variable < MIN_EVENTS_PER_VARIABLE:
        model_warnings.append(
            f"Low events per variable in Model 2 (EPV = {events_per_variable:.1f} < {MIN_EVENTS_PER_VARIABLE}). "
            "Estimates may be unstable; interpret with caution."
        )
    return model_warnings


# ---------------------------------------------------------------------------
# 7. Model fitting, metrics & model comparison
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
                "A model could not be estimated (singular matrix). Check for collinear or near-constant predictors."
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
    """95% CI for a single AUROC using the Hanley & McNeil (1982) standard error."""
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
    youden = tpr - fpr
    best = int(np.argmax(youden))
    return {
        "auroc": auc,
        "auroc_ci": hanley_mcneil_ci(auc, n_events, len(y) - n_events),
        "brier": float(brier_score_loss(y, probabilities)),
        "roc": pd.DataFrame(
            {"Threshold": np.minimum(thresholds, 1.0), "FPR (1 - Specificity)": fpr, "TPR (Sensitivity)": tpr}
        ),
        "youden": {
            "threshold": float(min(thresholds[best], 1.0)),
            "sensitivity": float(tpr[best]),
            "specificity": float(1 - fpr[best]),
        },
    }


def fit_model(y: pd.Series, X: pd.DataFrame, encodings: list[dict[str, Any]]) -> dict[str, Any]:
    """Fit one logistic model and extract LL, df, AUROC, ORs, CIs and p-values."""
    result, fit_warnings = fit_logistic_regression(y, X)
    probabilities = np.asarray(result.predict(X))
    return {
        "ll": float(result.llf),
        "df": int(result.df_model),
        "n_params": int(len(result.params)),
        "ll_null": float(result.llnull),
        "pseudo_r2": float(result.prsquared),
        "aic": float(result.aic),
        "bic": float(result.bic),
        "converged": bool(result.mle_retvals.get("converged", True)),
        "or_table": odds_ratio_table(result, encodings),
        "probabilities": probabilities,
        "summary_text": result.summary2(alpha=SIGNIFICANCE_LEVEL).as_text(),
        "warnings": fit_warnings,
        **discrimination_metrics(y, probabilities),
    }


def likelihood_ratio_test(ll1: float, df1: int, ll2: float, df2: int) -> dict[str, float]:
    """LRT for nested models: LR = 2 × (LL2 − LL1) ~ χ²(df2 − df1)."""
    ll_diff = ll2 - ll1
    lr_stat = max(2.0 * ll_diff, 0.0)
    df_diff = df2 - df1
    if df_diff <= 0:
        raise AnalysisError("Model 2 must have more parameters than Model 1 for the likelihood ratio test.")
    return {
        "ll_diff": ll_diff,
        "lr_stat": lr_stat,
        "df_diff": df_diff,
        "p_value": float(stats.chi2.sf(lr_stat, df_diff)),
    }


def delong_test(y: pd.Series, p1: np.ndarray, p2: np.ndarray) -> dict[str, float]:
    """Paired DeLong test for AUC2 − AUC1 (fast midrank algorithm, Sun & Xu 2014)."""
    y = np.asarray(y)
    positives, negatives = y == 1, y == 0
    m, n = int(positives.sum()), int(negatives.sum())
    predictions = np.vstack([p1, p2])

    tx = np.array([stats.rankdata(p[positives]) for p in predictions])
    ty = np.array([stats.rankdata(p[negatives]) for p in predictions])
    tz = np.array([stats.rankdata(np.concatenate([p[positives], p[negatives]])) for p in predictions])

    aucs = tz[:, :m].sum(axis=1) / (m * n) - (m + 1) / (2 * n)
    v01 = (tz[:, :m] - tx) / n
    v10 = 1.0 - (tz[:, m:] - ty) / m
    covariance = np.cov(v01) / m + np.cov(v10) / n

    contrast = np.array([-1.0, 1.0])
    delta = float(aucs[1] - aucs[0])
    se = float(np.sqrt(max(contrast @ covariance @ contrast, 0.0)))
    if se == 0:
        return {"delta": delta, "se": 0.0, "z": float("nan"), "p_value": float("nan"),
                "ci_lower": delta, "ci_upper": delta}
    z = delta / se
    return {
        "delta": delta, "se": se, "z": z,
        "p_value": float(2 * stats.norm.sf(abs(z))),
        "ci_lower": delta - 1.959964 * se,
        "ci_upper": delta + 1.959964 * se,
    }


def run_stage2_analysis(frame: pd.DataFrame, spec: ModelSpec, source: dict[str, Any]) -> dict[str, Any]:
    """End-to-end pipeline: preprocess → fit Model 1 and Model 2 on the same rows → LRT and ΔAUC."""
    prepared = prepare_model_data(frame, spec)
    baseline_encodings = [e for e in prepared.encodings if e["role"] == "baseline"]
    model1 = fit_model(prepared.y, prepared.X1, baseline_encodings)
    model2 = fit_model(prepared.y, prepared.X2, prepared.encodings)

    lrt = likelihood_ratio_test(model1["ll"], model1["df"], model2["ll"], model2["df"])
    delong = delong_test(prepared.y, model1["probabilities"], model2["probabilities"])
    n = len(prepared.y)
    n_events = int(prepared.y.sum())

    run_warnings = list(prepared.warnings)
    for label, model in (("Model 1", model1), ("Model 2", model2)):
        run_warnings += [f"{label}: {w}" for w in model["warnings"]]

    predictions = pd.DataFrame(
        {
            prepared.row_ids.name: prepared.row_ids.values,
            "Observed": prepared.y.values,
            "Model 1 probability": model1["probabilities"],
            "Model 2 probability": model2["probabilities"],
        }
    )
    return {
        "version": RESULTS_VERSION,
        "spec": asdict(spec),
        "formula_model1": spec.formula_model1,
        "formula_model2": spec.formula_model2,
        "source": {k: source.get(k) for k in ("filename", "sheet")},
        "fitted_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "event_value": prepared.event_value,
        "non_event_value": prepared.non_event_value,
        "n_input_rows": prepared.n_input_rows,
        "n_excluded": prepared.n_excluded,
        "n": n,
        "n_events": n_events,
        "event_rate": n_events / n,
        "model1": model1,
        "model2": model2,
        "lrt": lrt,
        "delta_auc": model2["auroc"] - model1["auroc"],
        "delong": delong,
        "encodings": prepared.encodings,
        "predictions": predictions,
        "warnings": run_warnings,
    }


# ---------------------------------------------------------------------------
# 8. Presentation (comparison table & plots)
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


def format_p_text(value: Any) -> str:
    formatted = format_p_value(value)
    return f"p {formatted}" if formatted.startswith("<") else f"p = {formatted}"


def _or_cell(table: pd.DataFrame, term: str) -> dict[str, Any] | None:
    rows = table.loc[table["Term"] == term]
    if rows.empty:
        return None
    row = rows.iloc[0]
    p_value = float(row["p-value"])
    return {
        "or": float(row["Adjusted OR"]),
        "lower": float(row["95% CI Lower"]),
        "upper": float(row["95% CI Upper"]),
        "p": p_value,
        "significant": bool(np.isfinite(p_value) and p_value < SIGNIFICANCE_LEVEL),
    }


def comparison_table(results: dict[str, Any]) -> list[dict[str, Any]]:
    """Rows for the side-by-side OR table, grouped into baseline confounders and
    one block per cluster domain (with its reference category shown)."""
    m1, m2 = results["model1"]["or_table"], results["model2"]["or_table"]
    rows: list[dict[str, Any]] = [{"kind": "group", "label": "Baseline confounders"}]
    for term in m2["Term"]:
        if term == "Intercept" or not any(
            e["role"] == "baseline" and (term == e["column"] or term.startswith(f"{e['column']}[T."))
            for e in results["encodings"]
        ):
            continue
        rows.append({
            "kind": "term", "term": term, "role": "baseline",
            "label": predictor_label(term, results["encodings"]),
            "m1": _or_cell(m1, term), "m2": _or_cell(m2, term),
        })

    for encoding in (e for e in results["encodings"] if e["role"] == "cluster"):
        column, reference = encoding["column"], encoding["reference"]
        rows.append({"kind": "group", "label": f"Phenotype clusters: {column}"})
        for level in encoding["levels"]:
            stats_ = encoding["level_stats"][level]
            if level == reference:
                rows.append({"kind": "reference", "label": f"{column} = {level}", **stats_})
                continue
            term = f"{column}[T.{level}]"
            rows.append({
                "kind": "term", "term": term, "role": "cluster",
                "label": f"{column} = {level}", **stats_,
                "m1": None, "m2": _or_cell(m2, term),
            })
    return rows


_PLOT_FONT = dict(family="Inter, system-ui, -apple-system, Segoe UI, sans-serif", size=13, color="#1f2937")
MODEL_COLORS = {"model1": "#2563eb", "model2": "#dc2626"}


def figure_to_dict(fig: go.Figure) -> dict[str, Any]:
    """Plotly figure as a JSON-safe dict, minus the bulky default theme."""
    figure = json.loads(fig.to_json())
    figure["layout"].pop("template", None)
    return figure


def roc_comparison_figure(results: dict[str, Any]) -> dict[str, Any]:
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=[0, 1], y=[0, 1], mode="lines", name="Random chance (AUC = 0.5)",
        line=dict(color="#9ca3af", dash="dash", width=1.5), hoverinfo="skip",
    ))
    for key, label in (("model1", "Model 1 · Baseline"), ("model2", "Model 2 · + Clusters")):
        model = results[key]
        roc = model["roc"]
        fig.add_trace(go.Scatter(
            x=roc["FPR (1 - Specificity)"], y=roc["TPR (Sensitivity)"], customdata=roc["Threshold"],
            mode="lines", name=f"{label} (AUC = {model['auroc']:.3f})",
            line=dict(color=MODEL_COLORS[key], width=2.6, shape="hv"),
            hovertemplate=(
                f"<b>{label}</b><br>1 − Specificity: %{{x:.3f}}<br>Sensitivity: %{{y:.3f}}"
                "<br>Threshold: %{customdata:.3f}<extra></extra>"
            ),
        ))
    fig.update_layout(
        font=_PLOT_FONT, margin=dict(l=60, r=20, t=20, b=55), height=480,
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="white",
        legend=dict(x=0.99, y=0.02, xanchor="right", yanchor="bottom", font=dict(size=11),
                    bgcolor="rgba(255,255,255,0.92)", bordercolor="#e5e7eb", borderwidth=1),
        xaxis=dict(title="1 − Specificity (False Positive Rate)", range=[-0.01, 1.01],
                   gridcolor="#f1f5f9", zeroline=False, constrain="domain"),
        yaxis=dict(title="Sensitivity (True Positive Rate)", range=[-0.01, 1.01],
                   gridcolor="#f1f5f9", zeroline=False, scaleanchor="x", scaleratio=1),
        hovermode="closest",
    )
    return figure_to_dict(fig)


def forest_figure(rows: list[dict[str, Any]]) -> dict[str, Any] | None:
    """Model 1 vs Model 2 adjusted ORs on a log scale, one row per predictor."""
    terms = [r for r in rows if r["kind"] == "term"][::-1]
    if not terms:
        return None
    positions = {r["term"]: i for i, r in enumerate(terms)}
    fig = go.Figure()
    for key, label, offset in (("m1", "Model 1", 0.17), ("m2", "Model 2", -0.17)):
        points = [
            (positions[r["term"]] + offset, r[key], r["label"]) for r in terms
            if r[key] and all(np.isfinite([r[key]["or"], r[key]["lower"], r[key]["upper"]]))
            and r[key]["lower"] > 0
        ]
        if not points:
            continue
        ys, cells, labels = zip(*points)
        color = MODEL_COLORS["model1" if key == "m1" else "model2"]
        fig.add_trace(go.Scatter(
            x=[c["or"] for c in cells], y=list(ys), mode="markers", name=label,
            marker=dict(size=9, symbol="square" if key == "m1" else "diamond", color=color),
            error_x=dict(
                type="data", symmetric=False, color=color, thickness=1.5, width=4,
                array=[c["upper"] - c["or"] for c in cells],
                arrayminus=[c["or"] - c["lower"] for c in cells],
            ),
            customdata=[[c["lower"], c["upper"], c["p"]] for c in cells], text=list(labels),
            hovertemplate=(
                f"<b>%{{text}}</b> · {label}<br>aOR = %{{x:.3f}}"
                "<br>95% CI %{customdata[0]:.3f} – %{customdata[1]:.3f}<br>p = %{customdata[2]:.4f}<extra></extra>"
            ),
        ))
    fig.add_vline(x=1, line=dict(color="#6b7280", dash="dot", width=1.2))
    fig.update_layout(
        font=_PLOT_FONT, height=max(320, 90 + 42 * len(terms)),
        margin=dict(l=10, r=20, t=10, b=55), paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="white",
        xaxis=dict(title="Adjusted odds ratio (log scale, 95% CI)", type="log", gridcolor="#f1f5f9"),
        yaxis=dict(tickmode="array", tickvals=list(range(len(terms))), ticktext=[r["label"] for r in terms],
                   automargin=True, gridcolor="#f8fafc", zeroline=False),
        legend=dict(orientation="h", x=0, y=1.02, yanchor="bottom"),
    )
    return figure_to_dict(fig)


def build_dashboard_view(results: dict[str, Any]) -> dict[str, Any]:
    rows = comparison_table(results)
    return {
        "rows": rows,
        "figures": {"roc": roc_comparison_figure(results), "forest": forest_figure(rows)},
    }


# ---------------------------------------------------------------------------
# 9. Exports (summary CSV & full Excel workbook)
# ---------------------------------------------------------------------------

SUMMARY_COLUMNS = [
    "section", "item", "description",
    "model_1_estimate", "model_1_ci_lower", "model_1_ci_upper", "model_1_p_value",
    "model_2_estimate", "model_2_ci_lower", "model_2_ci_upper", "model_2_p_value",
    "comparison",
]


def summary_records(results: dict[str, Any]) -> list[dict[str, Any]]:
    """One tidy table holding study info, fit metrics, LRT, ΔAUC and the
    side-by-side odds ratios (estimate = adjusted OR)."""
    m1, m2, lrt, delong = results["model1"], results["model2"], results["lrt"], results["delong"]
    spec = results["spec"]
    records: list[dict[str, Any]] = []

    def add(section, item, description, m1_est=None, m2_est=None, comparison=None, **extra):
        records.append({"section": section, "item": item, "description": description,
                        "model_1_estimate": m1_est, "model_2_estimate": m2_est, "comparison": comparison, **extra})

    add("study", "source_file", "Uploaded dataset", comparison=results["source"]["filename"])
    add("study", "outcome", f"Dependent variable (event = {results['event_value']})", comparison=spec["target"])
    add("study", "formula_model1", "Model 1 formula", comparison=results["formula_model1"])
    add("study", "formula_model2", "Model 2 formula", comparison=results["formula_model2"])
    add("study", "fitted_at_utc", "Time the models were fitted (UTC)", comparison=results["fitted_at"])
    add("study", "n_input_rows", "Rows in the uploaded dataset", comparison=results["n_input_rows"])
    add("study", "n_excluded_missing", "Rows excluded (complete-case)", comparison=results["n_excluded"])

    add("model_fit", "N", "Analysed sample size (identical for both models)", results["n"], results["n"])
    add("model_fit", "n_events", "Number of events", results["n_events"], results["n_events"])
    add("model_fit", "event_rate", "Event rate (proportion)", results["event_rate"], results["event_rate"])
    add("model_fit", "log_likelihood", "Log-likelihood (LL); comparison = LL2 − LL1", m1["ll"], m2["ll"], lrt["ll_diff"])
    add("model_fit", "df", "Degrees of freedom (predictors excl. intercept); comparison = df2 − df1",
        m1["df"], m2["df"], lrt["df_diff"])
    add("model_fit", "AIC", "Akaike information criterion; comparison = AIC2 − AIC1", m1["aic"], m2["aic"], m2["aic"] - m1["aic"])
    add("model_fit", "BIC", "Bayesian information criterion; comparison = BIC2 − BIC1", m1["bic"], m2["bic"], m2["bic"] - m1["bic"])
    add("model_fit", "McFadden_R2", "McFadden pseudo R²", m1["pseudo_r2"], m2["pseudo_r2"], m2["pseudo_r2"] - m1["pseudo_r2"])
    add("model_fit", "Brier", "Brier score (lower is better)", m1["brier"], m2["brier"], m2["brier"] - m1["brier"])
    add("discrimination", "AUROC", "Area under the ROC curve (95% CI Hanley–McNeil); comparison = ΔAUC",
        m1["auroc"], m2["auroc"], results["delta_auc"],
        model_1_ci_lower=m1["auroc_ci"][0], model_1_ci_upper=m1["auroc_ci"][1],
        model_2_ci_lower=m2["auroc_ci"][0], model_2_ci_upper=m2["auroc_ci"][1])

    add("comparison", "LR_stat", "Likelihood ratio χ² = 2 × (LL2 − LL1)", comparison=lrt["lr_stat"])
    add("comparison", "LR_df", "LRT degrees of freedom = df2 − df1", comparison=lrt["df_diff"])
    add("comparison", "LR_p_value", "LRT p-value, chi2.sf(LR_stat, df_diff)", comparison=lrt["p_value"])
    add("comparison", "delta_AUC", "ΔAUC = AUC2 − AUC1", comparison=results["delta_auc"])
    add("comparison", "delta_AUC_ci_lower", "ΔAUC 95% CI lower (DeLong)", comparison=delong["ci_lower"])
    add("comparison", "delta_AUC_ci_upper", "ΔAUC 95% CI upper (DeLong)", comparison=delong["ci_upper"])
    add("comparison", "delta_AUC_p_value", "Paired DeLong test p-value", comparison=delong["p_value"])

    for row in comparison_table(results):
        if row["kind"] == "reference":
            add("odds_ratio", row["label"], "Reference category", None, 1.0,
                comparison=f"reference (n = {row['n']}, events = {row['events']})")
        elif row["kind"] == "term":
            record: dict[str, Any] = {}
            for key, prefix in (("m1", "model_1"), ("m2", "model_2")):
                cell = row[key]
                if cell:
                    record.update({f"{prefix}_ci_lower": cell["lower"], f"{prefix}_ci_upper": cell["upper"],
                                   f"{prefix}_p_value": cell["p"]})
            add("odds_ratio", row["term"], row["label"],
                row["m1"]["or"] if row["m1"] else None, row["m2"]["or"] if row["m2"] else None,
                comparison="baseline confounder" if row["role"] == "baseline" else "cluster term", **record)
    return records


def build_summary_csv(results: dict[str, Any]) -> io.BytesIO:
    frame = pd.DataFrame(summary_records(results), columns=SUMMARY_COLUMNS)
    buffer = io.BytesIO()
    buffer.write(frame.to_csv(index=False, float_format="%.6g").encode("utf-8-sig"))
    buffer.seek(0)
    return buffer


def build_export_workbook(results: dict[str, Any]) -> io.BytesIO:
    sheets = {
        "Summary": pd.DataFrame(summary_records(results), columns=SUMMARY_COLUMNS),
        "Model1_Coefficients": results["model1"]["or_table"],
        "Model2_Coefficients": results["model2"]["or_table"],
        "Predictions": results["predictions"],
        "ROC_Model1": results["model1"]["roc"],
        "ROC_Model2": results["model2"]["roc"],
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
        width = min(max(len(v) for v in values) + 2, 70)
        worksheet.column_dimensions[worksheet.cell(row=1, column=idx).column_letter].width = width


def _export_name(results: dict[str, Any], suffix: str) -> str:
    stem = secure_filename(Path(results["source"]["filename"] or "dataset").stem) or "dataset"
    return f"stage2_{stem}_{datetime.now():%Y%m%d_%H%M}.{suffix}"


# ---------------------------------------------------------------------------
# 10. Routes & error handlers
# ---------------------------------------------------------------------------

app.add_template_filter(format_number, "num")
app.add_template_filter(format_p_value, "pval")
app.add_template_filter(format_p_text, "ptext")


@app.context_processor
def inject_globals():
    return {"retention_hours": WORKSPACE_RETENTION_HOURS, "significance": SIGNIFICANCE_LEVEL}


@app.before_request
def block_cross_site_writes():
    if request.method in {"POST", "PUT", "PATCH", "DELETE"}:
        fetch_site = request.headers.get("Sec-Fetch-Site")
        if fetch_site and fetch_site not in {"same-origin", "none"}:
            abort(403, description="Cross-site requests are not allowed.")


def load_results() -> dict[str, Any] | None:
    results = load_object("results")
    if results is not None and results.get("version") != RESULTS_VERSION:
        delete_object("results")
        return None
    return results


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
        "ref_prefix": REFERENCE_FIELD_PREFIX,
        "has_results": False,
    }
    if dataset is not None:
        summary = summarize_dataset(dataset["df"])
        context["summary"] = summary
        defaults = {
            **suggest_mapping(summary), "categorical": [], "cluster_refs": {}, "event_value": None,
            "missing_strategy": "complete_case",
        }
        context["form_state"] = {**defaults, **(session.get("form_state") or {})}
        context["missingness"] = load_object("missingness")
        context["has_results"] = load_results() is not None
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
    flash("Loaded the synthetic sample cohort.", "success")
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

    clusters = request.form.getlist("clusters")
    session["form_state"] = {
        "target": request.form.get("target"),
        "covariates": request.form.getlist("covariates"),
        "categorical": request.form.getlist("categorical"),
        "clusters": clusters,
        "cluster_refs": {c: request.form.get(REFERENCE_FIELD_PREFIX + c) for c in clusters},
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
            flash("Missingness report generated. Choose complete-case analysis to fit the models.", "info")
            return redirect(url_for("index", _anchor="missingness"))
        results = run_stage2_analysis(frame, spec, dataset)
    except AnalysisError as exc:
        flash(str(exc), "error")
        return redirect(url_for("index", _anchor="specify"))
    except Exception:
        logger.exception("Stage 2 analysis failed")
        flash("An unexpected error occurred while fitting the models. Check the selected columns and try again.", "error")
        return redirect(url_for("index", _anchor="specify"))

    save_object("results", results)
    save_object("missingness", report if report["rows_with_missing"] else None)
    if results["n_excluded"]:
        flash(
            f"Complete-case analysis: excluded {results['n_excluded']:,} of {results['n_input_rows']:,} rows "
            "with missing values, so both models use the same patients.",
            "warning",
        )
    return redirect(url_for("dashboard"))


@app.get("/dashboard")
def dashboard():
    results = load_results()
    if results is None:
        flash("Fit the models first to see the dashboard.", "info")
        return redirect(url_for("index"))
    try:
        view = build_dashboard_view(results)
    except Exception:
        logger.exception("Could not render stored results")
        delete_object("results")
        flash("Previous results could not be displayed. Please re-run the analysis.", "error")
        return redirect(url_for("index"))
    return render_template("dashboard.html", results=results, view=view, missingness=load_object("missingness"))


@app.get("/export_summary")
def export_summary():
    results = load_results()
    if results is None:
        flash("Run the analysis before exporting.", "error")
        return redirect(url_for("index"))
    try:
        payload = build_summary_csv(results)
    except Exception:
        logger.exception("CSV export failed")
        flash("Could not build the CSV export.", "error")
        return redirect(url_for("dashboard"))
    return send_file(payload, as_attachment=True, download_name=_export_name(results, "csv"), mimetype="text/csv")


@app.get("/export")
def export_workbook():
    results = load_results()
    if results is None:
        flash("Run the analysis before exporting.", "error")
        return redirect(url_for("index"))
    try:
        workbook = build_export_workbook(results)
    except Exception:
        logger.exception("Excel export failed")
        flash("Could not build the Excel export.", "error")
        return redirect(url_for("dashboard"))
    return send_file(
        workbook, as_attachment=True, download_name=_export_name(results, "xlsx"),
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
