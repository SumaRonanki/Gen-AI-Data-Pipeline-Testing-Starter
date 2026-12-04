"""Dataset profile, controlled defect injection, and benchmark metrics."""
from __future__ import annotations

import json
import random
import re
from pathlib import Path
from typing import Any

import pandas as pd

EXPECTED = ["Invoice", "StockCode", "Description", "Quantity", "InvoiceDate", "Price", "Customer ID", "Country"]


def read_data(path: str | Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    if len(df) > 5000:
        raise ValueError(f"Input has {len(df)} rows; maximum allowed is 5,000")
    return df


def profile(df: pd.DataFrame) -> dict[str, Any]:
    cols = {}
    for c in df.columns:
        s = df[c]
        values = s.dropna().unique().tolist()
        cols[c] = {"dtype": str(s.dtype), "missing_count": int(s.isna().sum()), "missing_fraction": float(s.isna().mean()), "unique_count": int(s.nunique(dropna=True)), "top_values": {str(k): int(v) for k, v in s.value_counts(dropna=True).head(5).items()}, "observed_values": [v.item() if hasattr(v, "item") else v for v in values] if len(values) <= 50 else None}
    edges = {}
    if "Invoice" in df:
        edges["cancellation_invoice_count"] = int(df["Invoice"].astype(str).str.upper().str.startswith("C").sum())
    if "Quantity" in df:
        edges["negative_quantity_count"] = int((pd.to_numeric(df["Quantity"], errors="coerce") < 0).sum())
    if "Customer ID" in df:
        edges["missing_customer_id_count"] = int(df["Customer ID"].isna().sum())
    if "Description" in df:
        edges["missing_description_count"] = int(df["Description"].isna().sum())
    if "Price" in df:
        p = pd.to_numeric(df["Price"], errors="coerce")
        edges["zero_price_count"] = int(p.eq(0).sum())
        edges["negative_price_count"] = int(p.lt(0).sum())
    if "Country" in df:
        edges["distinct_country_count"] = int(df["Country"].nunique(dropna=True))
    return {"rows": len(df), "columns": cols, "edge_case_counts": edges}


def demo_rules() -> dict:
    path = Path(__file__).resolve().parent.parent / "data" / "baseline_checks.json"
    return json.loads(path.read_text(encoding="utf-8"))


def is_retail_schema(df: pd.DataFrame) -> bool:
    """Whether this frame supports the fixed Online Retail II benchmark."""
    return set(EXPECTED).issubset(df.columns)


def _inferred_kind(series: pd.Series) -> str | None:
    """Infer only broad types that can be checked without business assumptions."""
    values = series.dropna()
    if values.empty:
        return None
    if pd.api.types.is_bool_dtype(values.dtype):
        return "boolean"
    if pd.api.types.is_numeric_dtype(values.dtype):
        return "numeric"
    # CSV date columns are commonly read as object/string. Require strong
    # evidence before treating text as dates so ordinary strings stay strings.
    numeric = pd.to_numeric(values, errors="coerce")
    if len(values) >= 3 and numeric.notna().mean() >= 0.7:
        return "numeric"
    parsed = pd.to_datetime(values, errors="coerce", format="mixed")
    if len(values) >= 3 and parsed.notna().mean() >= 0.7:
        return "datetime"
    if values.map(lambda value: isinstance(value, str)).all():
        return "string"
    return None


def _identifier_like(column: str) -> bool:
    parts = re.findall(r"[a-z0-9]+", column.lower())
    return any(part in {"id", "key", "code"} for part in parts)


def _nonnegative_measure_like(column: str) -> bool:
    parts = set(re.findall(r"[a-z0-9]+", column.lower()))
    return bool(parts & {"amount", "price", "quantity", "qty", "unit", "units", "count", "score", "rating", "age"})


def profile_starter_rules(df: pd.DataFrame, max_checks: int | None = None) -> dict:
    """Create a broad inventory of type and sample-supported checks for every CSV column."""
    checks = []
    for column in df.columns:
        kind = _inferred_kind(df[column])
        if kind is None:
            continue
        checks.append({
            "id": f"profile_type_{len(checks) + 1}",
            "op": "type", "column": column, "dtype": kind,
            # Type validity is independent of requiredness; do not infer a
            # required-field business rule from a small observed sample.
            "allow_missing": True,
            "rationale": f"Match the observed {kind} format for {column}.",
        })
        if max_checks is not None and len(checks) >= max_checks:
            return {"version": 1, "checks": checks}

    for column in df.columns:
        series = df[column]
        name = re.sub(r"[^A-Za-z0-9_]+", "_", str(column)).strip("_").lower() or "field"
        if _identifier_like(str(column)) and not series.isna().any() and series.is_unique:
            checks.append({"id": f"required_{name}", "op": "not_null", "column": column,
                           "rationale": "Identifier is complete in this sample; review requiredness."})
            checks.append({"id": f"unique_{name}", "op": "unique", "column": column,
                           "rationale": "Identifier is unique in this sample; review uniqueness."})
        if _nonnegative_measure_like(str(column)):
            numeric = pd.to_numeric(series, errors="coerce").dropna()
            if not series.isna().any() and not numeric.empty and numeric.ge(0).all():
                checks.append({"id": f"nonnegative_{name}", "op": "range", "column": column, "min": 0,
                               "rationale": "Observed measure is nonnegative; confirm this domain rule."})
        values = series.dropna().unique().tolist()
        if (len(values) >= 2 and len(values) <= 10 and len(values) < len(df)
                and not series.isna().any() and (pd.api.types.is_bool_dtype(series.dtype)
                                                or pd.api.types.is_object_dtype(series.dtype)
                                                or pd.api.types.is_string_dtype(series.dtype))):
            clean_values = [v.item() if hasattr(v, "item") else v for v in values]
            checks.append({"id": f"sample_values_{name}", "op": "allowed_values", "column": column,
                           "values": clean_values,
                           "rationale": "Treat observed low-cardinality values as a sample domain; review."})
        if max_checks is not None and len(checks) >= max_checks:
            break
    return {"version": 1, "checks": checks}


def inject_generic_defects(clean: pd.DataFrame, seed: int = 623) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Inject type and profile-based heuristic defects with explicit labels."""
    if clean.empty or len(clean.columns) == 0:
        raise ValueError("The uploaded CSV must contain at least one row and one column")
    clean = clean.reset_index(drop=True)
    rng = random.Random(seed)
    candidates: list[tuple[str, str, Any]] = []
    for column in clean.columns:
        kind = _inferred_kind(clean[column])
        nonmissing = clean.index[clean[column].notna()].tolist()
        if not nonmissing or kind is None:
            continue
        marker: Any = {"numeric": "not-a-number", "datetime": "not-a-date", "string": 987654321, "boolean": "not-a-boolean"}[kind]
        candidates.append((column, kind, marker))
    if not candidates:
        raise ValueError("No non-empty columns with a recognizable basic type were found")

    # Cover different type families when possible; cap at three to keep the
    # synthetic benchmark interpretable on arbitrary input data.
    selected: list[tuple[str, str, Any]] = []
    used_kinds: set[str] = set()
    for candidate in candidates:
        if candidate[1] not in used_kinds:
            selected.append(candidate)
            used_kinds.add(candidate[1])
        if len(selected) == 3:
            break
    for candidate in candidates:
        if len(selected) == 3:
            break
        if candidate not in selected:
            selected.append(candidate)

    base = clean.copy()
    base.insert(0, "record_id", [f"clean_{i:05d}" for i in range(len(base))])
    base["is_defective"] = False
    corrupted, ledger = [], []
    id_columns = [column for column in clean.columns if _identifier_like(str(column))
                  and not clean[column].isna().any() and clean[column].is_unique]
    used_ids = {column: set(clean[column].astype(str)) for column in id_columns}
    id_counters = {column: 1 for column in id_columns}

    def add_copy(family: str, column: str, value: Any, expected: str, source_row: int) -> str:
        row = clean.iloc[source_row].copy()
        row[column] = value
        record_id = f"defect_{len(corrupted) + 1}_{family}"
        # Keep synthetic copies valid for unrelated identifier checks, so
        # only the intentionally injected defect is measured on that row.
        for id_column in id_columns:
            if id_column == column:
                continue
            counter = id_counters[id_column]
            if pd.api.types.is_numeric_dtype(clean[id_column].dtype):
                candidate: Any = float(pd.to_numeric(clean[id_column], errors="coerce").max()) + counter
                while str(candidate) in used_ids[id_column]:
                    counter += 1
                    candidate += 1
            else:
                candidate = f"__seeded_id_{counter}__"
                while str(candidate) in used_ids[id_column]:
                    counter += 1
                    candidate = f"__seeded_id_{counter}__"
            row[id_column] = candidate
            used_ids[id_column].add(str(candidate))
            id_counters[id_column] = counter + 1
        row["record_id"] = record_id
        row["is_defective"] = True
        corrupted.append(row)
        ledger.append({"record_id": record_id, "source_row": source_row,
                       "defect_family": family, "column": column,
                       "injected_value": str(value), "expected_check_family": expected,
                       "expected_label": "defective"})
        return record_id

    for column, kind, marker in selected:
        eligible = clean.index[clean[column].notna()].tolist()
        source_row = rng.choice(eligible)
        family = f"{column}_invalid_{kind}".lower().replace(" ", "_")
        add_copy(family, column, marker, "type", source_row)

    # Name-and-profile heuristics allow a broader but still explainable test
    # set. These assumptions are surfaced in the rule rationale and UI.
    if id_columns:
        column = id_columns[0]
        source = int(rng.choice(clean.index[clean[column].notna()].tolist()))
        add_copy("required_identifier_missing", column, None, "not_null", source)

        if len(clean) >= 2:
            anchor, duplicate_source = rng.sample(clean.index.tolist(), 2)
            duplicate_value = clean.iloc[anchor][column]
            duplicate_record = add_copy("identifier_duplicate_copy", column, duplicate_value, "unique", int(duplicate_source))
            anchor_id = f"clean_{int(anchor):05d}"
            base.loc[anchor, "is_defective"] = True
            ledger.append({"record_id": anchor_id, "source_row": int(anchor),
                           "defect_family": "identifier_duplicate_anchor", "column": column,
                           "injected_value": str(duplicate_value), "expected_check_family": "unique",
                           "expected_label": "defective", "paired_record_id": duplicate_record})

    for column in clean.columns:
        if not _nonnegative_measure_like(str(column)):
            continue
        numeric = pd.to_numeric(clean[column], errors="coerce")
        valid = numeric.dropna()
        if clean[column].isna().any() or valid.empty or not valid.ge(0).all():
            continue
        source = int(rng.choice(clean.index[numeric.notna()].tolist()))
        original = float(numeric.loc[source])
        add_copy(f"{column}_negative_value".lower().replace(" ", "_"), column,
                 -abs(original) - 1.0, "range", source)
        break

    for column in clean.columns:
        series = clean[column]
        values = series.dropna().unique().tolist()
        if not (2 <= len(values) <= 10 and len(values) < len(clean) and not series.isna().any()):
            continue
        if not (pd.api.types.is_bool_dtype(series.dtype) or pd.api.types.is_object_dtype(series.dtype)
                or pd.api.types.is_string_dtype(series.dtype)):
            continue
        marker = "__unseen_test_value__"
        while marker in set(map(str, values)):
            marker += "_x"
        source = int(rng.choice(clean.index[series.notna()].tolist()))
        add_copy(f"{column}_unseen_category".lower().replace(" ", "_"), column,
                 marker, "allowed_values", source)
        break
    eval_df = pd.concat([base, pd.DataFrame(corrupted)], ignore_index=True)
    return eval_df, pd.DataFrame(ledger)


def inject_defects(clean: pd.DataFrame, seed: int = 623) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Create one controlled row-copy per applicable defect family; retain clean rows."""
    missing = set(EXPECTED) - set(clean.columns)
    if missing:
        return inject_generic_defects(clean, seed)
    rng = random.Random(seed)
    base = clean.copy().reset_index(drop=True)
    base.insert(0, "record_id", [f"clean_{i:05d}" for i in range(len(base))])
    base["is_defective"] = False
    corrupted, ledger = [], []
    families = [
        ("quantity_text", "Quantity", "not-a-number", "type"),
        ("price_negative", "Price", "negative_price", "range"),
        ("stockcode_missing", "StockCode", None, "not_null"),
        ("invoice_date_invalid", "InvoiceDate", "not-a-date", "type"),
        ("country_unseen", "Country", "Atlantis", "allowed_values"),
        ("customer_id_malformed", "Customer ID", "not-a-customer-id", "type"),
        ("price_text", "Price", "not-a-price", "type"),
        ("description_wrong_type", "Description", 42, "type"),
        ("invoice_missing", "Invoice", None, "not_null"),
    ]
    eligible = pd.Series(True, index=clean.index)
    eligible &= pd.to_numeric(clean["Quantity"], errors="coerce").ge(0)
    eligible &= clean["Customer ID"].notna()
    eligible &= clean["Description"].notna()
    eligible_indexes = clean.index[eligible].tolist()
    if len(eligible_indexes) < len(families):
        raise ValueError("Not enough eligible clean rows for the controlled defect families")
    # Inject only into rows that pass the edge-case-sensitive candidate checks,
    # so an unrelated valid return/missing value cannot masquerade as detection.
    row_indexes = rng.sample(eligible_indexes, len(families))
    price_text_index = next((i for i in eligible_indexes if pd.to_numeric(clean.iloc[i]["Price"], errors="coerce") >= 0), None)
    if price_text_index is None:
        raise ValueError("No eligible nonnegative-price row available for the text-price defect")
    while price_text_index in row_indexes:
        price_text_index = next((i for i in eligible_indexes if i not in row_indexes and pd.to_numeric(clean.iloc[i]["Price"], errors="coerce") >= 0), None)
        if price_text_index is None:
            raise ValueError("Not enough distinct eligible rows for independent price defects")
    for (family, column, injected, expected), i in zip(families, row_indexes):
        if family == "price_text":
            i = price_text_index
        row = clean.iloc[i].copy()
        if family == "price_negative":
            row[column] = -abs(float(row[column])) - 1.0
        else:
            row[column] = injected
        record_id = f"defect_{family}"
        row["record_id"] = record_id
        row["is_defective"] = True
        corrupted.append(row)
        ledger.append({"record_id": record_id, "source_row": i, "defect_family": family, "column": column, "injected_value": str(row[column]), "expected_check_family": expected, "expected_label": "defective"})
    eval_df = pd.concat([base, pd.DataFrame(corrupted)], ignore_index=True)
    return eval_df, pd.DataFrame(ledger)


def compute_metrics(df: pd.DataFrame, flags: pd.Series) -> dict:
    y = df["is_defective"].astype(bool).reset_index(drop=True)
    p = flags.astype(bool).reset_index(drop=True)
    tp, fp, fn, tn = int((p & y).sum()), int((p & ~y).sum()), int((~p & y).sum()), int((~p & ~y).sum())
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    return {"true_positive": tp, "false_positive": fp, "false_negative": fn, "true_negative": tn, "precision": precision, "recall": recall, "f1": 2 * precision * recall / (precision + recall) if precision + recall else 0.0, "false_alarm_ratio": fp / (fp + tn) if fp + tn else 0.0}


def prepare_labeled_evaluation(clean: pd.DataFrame, labels: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Attach independent row labels from a separate ground-truth file."""
    required = {"record_id", "is_error", "defect_family", "expected_check_family", "column"}
    if not required.issubset(labels.columns):
        raise ValueError("Truth labels must include record_id, is_error, defect_family, expected_check_family, and column")
    if "record_id" not in clean.columns:
        raise ValueError("Labeled evaluation requires a record_id column in the data CSV")
    if clean["record_id"].astype(str).duplicated().any() or labels["record_id"].astype(str).duplicated().any():
        raise ValueError("record_id values must be unique in both the data and truth-label files")
    data_ids = set(clean["record_id"].astype(str))
    label_ids = set(labels["record_id"].astype(str))
    if data_ids != label_ids or len(clean) != len(labels):
        raise ValueError("Truth labels must contain exactly one row for every record_id in the data CSV")

    truth = labels.copy()
    truth["record_id"] = truth["record_id"].astype(str)
    def parse_truth(value: Any) -> bool:
        if isinstance(value, bool):
            return value
        normalized = str(value).strip().lower()
        if normalized in {"true", "1", "yes"}:
            return True
        if normalized in {"false", "0", "no"}:
            return False
        raise ValueError("is_error values must be true or false")

    truth_values = truth["is_error"].map(parse_truth)
    truth["is_defective"] = truth_values
    truth = truth.set_index("record_id")
    result = clean.copy().reset_index(drop=True)
    result["record_id"] = result["record_id"].astype(str)
    result["is_defective"] = result["record_id"].map(truth["is_defective"]).astype(bool)
    positions = {record_id: index for index, record_id in enumerate(result["record_id"])}
    ledger = truth.loc[truth["is_defective"]].reset_index()[["record_id", "defect_family", "expected_check_family", "column"]]
    ledger["source_row"] = ledger["record_id"].map(positions)
    value_by_id = result.set_index("record_id")
    ledger["injected_value"] = [str(value_by_id.loc[row.record_id, row.column]) for row in ledger.itertuples()]
    ledger["expected_label"] = "defective"
    return result, ledger[["record_id", "source_row", "defect_family", "column", "injected_value", "expected_check_family", "expected_label"]]
