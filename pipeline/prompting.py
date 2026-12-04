"""Build the same bounded model prompt for CLI and Streamlit use."""
from __future__ import annotations

import json
import re

import pandas as pd

from .benchmark import is_retail_schema, profile, profile_starter_rules


def build_prompt(df: pd.DataFrame) -> str:
    if not is_retail_schema(df):
        return build_profile_prompt(df)
    data_profile = profile(df)
    compact = {
        "rows": data_profile["rows"],
        "fields": {name: {"dtype": details["dtype"], "missing": details["missing_count"]} for name, details in data_profile["columns"].items()},
        "valid_patterns": data_profile["edge_case_counts"],
    }
    return (
        "Translate these documented validation requirements into the supported JSON rule format. Return only {\"version\":1,\"checks\":[...]}; make one rule for each numbered requirement, exactly 8 rules. "
        "1) Invoice is required: not_null Invoice. 2) StockCode is required: not_null StockCode. "
        "3) Quantity must be numeric; negative returns are valid: type numeric Quantity. "
        "4) Price must be numeric: type numeric Price. 5) Price must be >= 0, with zero allowed: range Price min 0. "
        "6) InvoiceDate must parse as datetime: type datetime InvoiceDate. "
        "7) Customer ID is numeric when present but may be missing: type numeric Customer ID, allow_missing true. "
        "8) Description is text when present but may be missing: type string Description, allow_missing true. "
        "Use one column per rule, concise rationale <= 8 words, unique short ids, and only supported arguments. "
        "Do not add Country or uniqueness rules. Do not change, combine, omit, or invent requirements. Never write code. "
        "Supported ops: not_null, type, range, allowed_values, unique, max_null_fraction, compare_columns.\nPROFILE:\n"
        + json.dumps(compact, separators=(",", ":"), default=str)
    )


def build_profile_prompt(df: pd.DataFrame) -> str:
    """Ask for schema and sample-pattern checks for a user-provided CSV."""
    data_profile = profile(df)
    inferred_types = {rule["column"]: rule["dtype"] for rule in profile_starter_rules(df)["checks"] if rule["op"] == "type"}
    fields = {}
    for name, details in data_profile["columns"].items():
        series = df[name]
        numeric = pd.to_numeric(series, errors="coerce").dropna()
        observed = series.dropna().unique().tolist()
        tokens = set(re.findall(r"[a-z0-9]+", name.lower()))
        id_candidate = bool(tokens & {"id", "key", "code"}) and not series.isna().any() and series.is_unique
        nonnegative_candidate = bool(tokens & {"amount", "price", "quantity", "qty", "unit", "units", "count", "score", "rating", "age"}) and not series.isna().any() and not numeric.empty and numeric.ge(0).all()
        category_candidate = (2 <= len(observed) <= 10 and len(observed) < len(df)
                              and not series.isna().any()
                              and (pd.api.types.is_bool_dtype(series.dtype)
                                   or pd.api.types.is_object_dtype(series.dtype)
                                   or pd.api.types.is_string_dtype(series.dtype)))
        suggested = []
        if inferred_types.get(name):
            suggested.append(f"type:{inferred_types[name]}")
        if id_candidate:
            suggested.extend(["not_null", "unique"])
        if nonnegative_candidate:
            suggested.append("range:min0")
        if category_candidate:
            suggested.append("allowed_values")
        fields[name] = {
            "dtype": details["dtype"],
            "inferred_type": inferred_types.get(name),
            "missing_count": details["missing_count"],
            "unique_count": details["unique_count"],
            "examples": list(details["top_values"].keys())[:3],
            "numeric_min": float(numeric.min()) if not numeric.empty else None,
            "numeric_max": float(numeric.max()) if not numeric.empty else None,
            "sample_categories": [v.item() if hasattr(v, "item") else v for v in observed] if 2 <= len(observed) <= 10 else None,
            "profile_suggested_checks": suggested,
        }
    compact = {
        "rows": data_profile["rows"],
        "fields": fields,
    }
    return (
        "Independently suggest as many useful validation checks as the evidence supports, up to 24 total, across the supplied columns. "
        "The app executes every accepted check; do not stop after one check per column when distinct checks are justified. "
        "The app tests type errors, missing values in identifier-like fields, repeated identifiers, negative values in clearly named "
        "nonnegative measures, comparisons between clearly paired fields, and values outside small observed categories. "
        "Return only {\"version\":1,\"checks\":[...]}. Supported operations for this task: "
        "type, not_null, unique, range, allowed_values, max_null_fraction, compare_columns. Use the supplied inferred_type for type rules; it is a profile fact, not a business rule. "
        "Use type checks for numeric, string, datetime, and boolean fields; "
        "set allow_missing=true on type checks. Suggest not_null and unique only for ID/key/code-like columns that have no "
        "missing values and are unique in the sample. Suggest range min=0 only when the field name clearly indicates a "
        "nonnegative measure and the sample minimum is >=0. Suggest allowed_values only for clearly categorical columns with "
        "2 to 10 observed values, using the displayed sample_categories. Use profile_suggested_checks as a checklist of potential "
        "rules and translate each applicable item into an explicit JSON check. For allowed_values, copy sample_categories exactly. "
        "Use max_null_fraction or compare_columns only if a threshold or paired-field relationship is clear from names and data. "
        "These are sample-derived assumptions, so state that "
        "they need human review in the rationale. Do not invent business rules, use unseen columns, or write code. Give every "
        "rule a distinct short ID.\nPROFILE:\n"
        + json.dumps(compact, separators=(",", ":"), default=str)
    )
