"""Strict schema validation and allowlisted pandas check execution."""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

OPS = {"not_null", "type", "allowed_values", "range", "unique", "max_null_fraction", "compare_columns"}
COMMON = {"id", "op", "rationale"}
ARGS = {
    "not_null": {"column"}, "type": {"column", "dtype", "allow_missing"},
    "allowed_values": {"column", "values"}, "range": {"column", "min", "max"},
    "unique": {"column"}, "max_null_fraction": {"column", "max_fraction"},
    "compare_columns": {"left", "operator", "right"},
}


class RuleError(ValueError):
    """A proposed check is outside the supported rule language."""


def normalize_model_candidate(payload: Any) -> tuple[Any, list[dict]]:
    """Repair only mechanical ID collisions; leave rule meaning unchanged.

    Exact repeated rule objects are removed, and repeated/missing IDs are
    replaced with deterministic operation/column IDs. The original model text
    should still be retained separately for audit.
    """
    if not isinstance(payload, dict) or not isinstance(payload.get("checks"), list):
        return payload, []
    normalized = dict(payload)
    checks: list[Any] = []
    notes: list[dict] = []
    seen_rule_json: set[str] = set()
    seen_ids: set[str] = set()
    for index, original in enumerate(payload["checks"]):
        if isinstance(original, dict):
            signature = json.dumps(original, sort_keys=True, default=str)
            if signature in seen_rule_json:
                notes.append({"index": index, "action": "removed_exact_duplicate", "id": original.get("id")})
                continue
            seen_rule_json.add(signature)
            rule = dict(original)
            old_id = rule.get("id")
            if not isinstance(old_id, str) or not old_id.strip() or old_id in seen_ids:
                operation = str(rule.get("op", "check"))
                column = str(rule.get("column", rule.get("left", "rule")))
                base = re.sub(r"[^A-Za-z0-9_]+", "_", f"{operation}_{column}").strip("_").lower() or "check"
                new_id = base
                suffix = 2
                while new_id in seen_ids:
                    new_id = f"{base}_{suffix}"
                    suffix += 1
                rule["id"] = new_id
                notes.append({"index": index, "action": "replaced_missing_or_duplicate_id", "old_id": old_id, "new_id": new_id})
            seen_ids.add(rule["id"])
            checks.append(rule)
        else:
            checks.append(original)
    normalized["checks"] = checks
    return normalized, notes


def validate_rules(payload: Any, columns: list[str]) -> tuple[list[dict], list[dict]]:
    """Return accepted and rejected rules. Never evaluate model-provided code."""
    rejected: list[dict] = []
    if not isinstance(payload, dict) or set(payload) != {"version", "checks"} or payload.get("version") != 1 or not isinstance(payload.get("checks"), list):
        return [], [{"index": None, "reason": "Expected exactly {version: 1, checks: [...]}"}]
    accepted: list[dict] = []
    seen: set[str] = set()
    for i, rule in enumerate(payload["checks"]):
        try:
            if not isinstance(rule, dict) or not isinstance(rule.get("op"), str) or rule["op"] not in OPS:
                raise RuleError("Unknown operation or malformed check")
            op = rule["op"]
            if set(rule) - (COMMON | ARGS[op]) or not COMMON.issubset(rule):
                raise RuleError("Unknown or missing check fields")
            if not isinstance(rule["id"], str) or not rule["id"].strip() or rule["id"] in seen:
                raise RuleError("Check id must be non-empty and unique")
            if not isinstance(rule["rationale"], str) or len(rule["rationale"]) > 500:
                raise RuleError("Rationale must be text of at most 500 characters")
            if op == "compare_columns":
                if rule.get("left") not in columns or rule.get("right") not in columns:
                    raise RuleError("Unknown comparison column")
                if rule.get("operator") not in {"gt", "ge", "lt", "le", "eq"}:
                    raise RuleError("Unsupported comparison operator")
            elif rule.get("column") not in columns:
                raise RuleError(f"Unknown column: {rule.get('column')}")
            if op == "type" and rule.get("dtype") not in {"numeric", "string", "datetime", "boolean"}:
                raise RuleError("Unsupported dtype")
            if op == "type" and "allow_missing" in rule and not isinstance(rule["allow_missing"], bool):
                raise RuleError("allow_missing must be boolean")
            if op == "allowed_values" and (not isinstance(rule.get("values"), list) or not rule["values"] or len(rule["values"]) > 200):
                raise RuleError("values must be a non-empty list (max 200)")
            if op == "allowed_values" and any(not isinstance(v, (str, int, float, bool)) or isinstance(v, float) and (not pd.notna(v) or abs(v) == float("inf")) for v in rule["values"]):
                raise RuleError("values must contain only finite strings, numbers, or booleans")
            if op == "range":
                if not ({"min", "max"} & set(rule)):
                    raise RuleError("range requires min and/or max")
                for bound in ("min", "max"):
                    if bound in rule and (isinstance(rule[bound], bool) or not isinstance(rule[bound], (int, float)) or not pd.notna(rule[bound]) or abs(rule[bound]) == float("inf")):
                        raise RuleError(f"{bound} must be a finite number")
                if "min" in rule and "max" in rule and rule["min"] > rule["max"]:
                    raise RuleError("min cannot exceed max")
            if op == "max_null_fraction" and (isinstance(rule.get("max_fraction"), bool) or not isinstance(rule.get("max_fraction"), (int, float)) or not 0 <= rule["max_fraction"] <= 1):
                raise RuleError("max_fraction must be between 0 and 1")
            seen.add(rule["id"])
            accepted.append(rule)
        except (KeyError, TypeError, RuleError) as exc:
            rejected.append({"index": i, "id": rule.get("id") if isinstance(rule, dict) else None, "reason": str(exc)})
    return accepted, rejected


def load_rules(path: str | Path) -> Any:
    with open(path, encoding="utf-8") as stream:
        return json.load(stream)


def assess_profile(rules: list[dict], df: pd.DataFrame) -> list[dict]:
    """Surface rule assumptions that conflict with values observed in the input CSV."""
    findings: list[dict] = []
    for rule in rules:
        op, column = rule["op"], rule.get("column")
        if op == "compare_columns":
            if rule.get("left") not in df.columns or rule.get("right") not in df.columns:
                continue
            series = None
        else:
            if column not in df.columns:
                continue
            series = df[column]
        if op == "not_null" and series.isna().any():
            findings.append({"id": rule["id"], "severity": "review", "message": f"{int(series.isna().sum())} sample rows have missing {column} values."})
        elif op in {"max_null_fraction", "compare_columns"}:
            failures = int((~evaluate_rule(df, rule).fillna(False).astype(bool)).sum())
            if failures:
                target = column if column is not None else f"{rule.get('left')} {rule.get('operator')} {rule.get('right')}"
                findings.append({"id": rule["id"], "severity": "review", "message": f"The proposed {op} check fails for {failures} rows in the sample ({target}); verify the assumption."})
        elif op == "allowed_values":
            omitted = int((series.notna() & ~series.isin(rule["values"])).sum())
            if omitted:
                findings.append({"id": rule["id"], "severity": "review", "message": f"{omitted} non-missing sample values fall outside this allowed-values list."})
        elif op == "range":
            numeric = pd.to_numeric(series, errors="coerce")
            outside = numeric.notna()
            if "min" in rule:
                outside &= numeric.lt(rule["min"])
            if "max" in rule:
                outside &= numeric.gt(rule["max"])
            count = int(outside.sum())
            if count:
                findings.append({"id": rule["id"], "severity": "review", "message": f"{count} numeric sample values fall outside the proposed range."})
        elif op == "unique":
            invalid = int(series.duplicated(keep=False).sum())
            if invalid:
                findings.append({"id": rule["id"], "severity": "review", "message": f"{invalid} sample rows repeat a value in {column}; confirm the field must be unique."})
        elif op == "type" and rule.get("dtype") in {"numeric", "datetime", "boolean", "string"}:
            if rule["dtype"] == "boolean":
                invalid_mask = series.notna() & series.map(lambda x: not isinstance(x, (bool, np.bool_)))
            elif rule["dtype"] == "string":
                invalid_mask = series.notna() & series.map(lambda x: not isinstance(x, str))
            else:
                converted = pd.to_numeric(series, errors="coerce") if rule["dtype"] == "numeric" else pd.to_datetime(series, errors="coerce")
                invalid_mask = series.notna() & converted.isna()
            invalid = int(invalid_mask.sum())
            if invalid:
                findings.append({"id": rule["id"], "severity": "review", "message": f"{invalid} non-missing sample values do not match the proposed {rule['dtype']} type."})
    return findings


def evaluate_rule(df: pd.DataFrame, rule: dict) -> pd.Series:
    op = rule["op"]
    if op == "not_null":
        return df[rule["column"]].notna()
    if op == "type":
        s = df[rule["column"]]
        missing_ok = s.isna() if rule.get("allow_missing", False) else pd.Series(False, index=s.index)
        if rule["dtype"] == "numeric":
            return missing_ok | (s.notna() & pd.to_numeric(s, errors="coerce").notna())
        if rule["dtype"] == "string":
            return missing_ok | (s.notna() & s.map(lambda x: isinstance(x, str)))
        if rule["dtype"] == "datetime":
            return missing_ok | (s.notna() & pd.to_datetime(s, errors="coerce").notna())
        return missing_ok | (s.notna() & s.map(lambda x: isinstance(x, (bool, np.bool_))))
    if op == "allowed_values":
        s = df[rule["column"]]
        return s.isna() | s.isin(rule["values"])
    if op == "range":
        s = pd.to_numeric(df[rule["column"]], errors="coerce")
        ok = s.notna()
        if "min" in rule:
            ok &= s.ge(rule["min"])
        if "max" in rule:
            ok &= s.le(rule["max"])
        return df[rule["column"]].notna() & ok
    if op == "unique":
        return ~df[rule["column"]].duplicated(keep=False)
    if op == "max_null_fraction":
        return pd.Series(df[rule["column"]].isna().mean() <= rule["max_fraction"], index=df.index)
    if op == "compare_columns":
        a, b = df[rule["left"]], df[rule["right"]]
        valid = a.notna() & b.notna()
        result = pd.Series(False, index=df.index)
        if valid.any():
            fn = {"gt": a.loc[valid].gt, "ge": a.loc[valid].ge, "lt": a.loc[valid].lt, "le": a.loc[valid].le, "eq": a.loc[valid].eq}[rule["operator"]]
            result.loc[valid] = fn(b.loc[valid])
        return result
    raise RuleError("Operation was not allowlisted")


def evaluate_rules(df: pd.DataFrame, rules: list[dict]) -> pd.DataFrame:
    result = pd.DataFrame({"record_id": df["record_id"] if "record_id" in df else df.index.astype(str)})
    for rule in rules:
        result[rule["id"]] = ~evaluate_rule(df, rule).fillna(False).astype(bool)
    ids = [rule["id"] for rule in rules]
    result["flagged"] = result[ids].any(axis=1) if ids else False
    return result


def combine_profile_and_model_rules(starter_rules: list[dict], model_rules: list[dict], df: pd.DataFrame) -> tuple[dict, list[dict]]:
    """Combine profile and model rules without hiding rules that flag input rows.

    Conflicts are reported for human review, but every schema-valid distinct
    candidate remains in the executable set so real defects are not filtered out.
    """
    combined = [dict(rule) for rule in starter_rules]

    def signature(rule: dict) -> str:
        return json.dumps({key: value for key, value in rule.items() if key not in {"id", "rationale"}}, sort_keys=True, default=str)

    seen = {signature(rule) for rule in combined}
    notes: list[dict] = []
    for rule in model_rules:
        rule_signature = signature(rule)
        if rule_signature in seen:
            notes.append({"id": rule["id"], "action": "already_covered_by_starter", "reason": "An equivalent starter check is already included."})
            continue
        observed_conflicts = assess_profile([rule], df)
        reason = "Included and executed; review this sample-derived assumption before relying on it."
        if observed_conflicts:
            reason = f"Included and executed despite {len(observed_conflicts)} observed profile warning(s); inspect flagged rows."
        seen.add(rule_signature)
        combined.append(dict(rule))
        notes.append({"id": rule["id"], "action": "added_for_evaluation", "reason": reason})
    normalized, id_notes = normalize_model_candidate({"version": 1, "checks": combined})
    notes.extend(id_notes)
    return normalized, notes
