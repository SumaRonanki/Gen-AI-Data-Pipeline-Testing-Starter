"""Command line entry points for the DATA 623 benchmark."""
from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from .benchmark import compute_metrics, demo_rules, inject_defects, profile, read_data
from .prompting import build_prompt
from .rules import assess_profile, evaluate_rules, load_rules, validate_rules

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATA = ROOT / "data" / "online_retail_ii_sample.csv"
if not DEFAULT_DATA.exists():
    DEFAULT_DATA = ROOT / "data" / "demo_online_retail.csv"


def main() -> None:
    parser = argparse.ArgumentParser(prog="pipeline", description="Safe data quality test generator benchmark")
    subs = parser.add_subparsers(dest="command", required=True)
    p_profile = subs.add_parser("profile", help="Summarize schema, missingness, and common values")
    p_profile.add_argument("--input", default=str(DEFAULT_DATA))
    p_run = subs.add_parser("run", help="Run baseline or supplied model checks against seeded defects")
    p_run.add_argument("--input", default=str(DEFAULT_DATA))
    p_run.add_argument("--checks", help="AI/model-proposed JSON rule file; omit for a baseline-only run")
    p_run.add_argument("--seed", type=int, default=623)
    p_prompt = subs.add_parser("prompt", help="Print a model prompt using the selected dataset profile")
    p_prompt.add_argument("--input", default=str(DEFAULT_DATA))
    args = parser.parse_args()
    source = Path(args.input)
    df = read_data(source)
    if args.command == "profile":
        print(json.dumps(profile(df), indent=2))
        return
    if args.command == "prompt":
        print(build_prompt(df))
        return
    eval_df, ledger = inject_defects(df, args.seed)
    baseline, baseline_rejected = validate_rules(demo_rules(), list(df.columns))
    baseline_checks = evaluate_rules(eval_df, baseline)
    baseline_per_check = {rule["id"]: compute_metrics(eval_df, baseline_checks[rule["id"]]) for rule in baseline}
    comparisons = {"human_baseline": {"aggregate": compute_metrics(eval_df, baseline_checks["flagged"]), "per_check": baseline_per_check}}
    profile_findings: list[dict] = []
    rejected_by_set = {"human_baseline": baseline_rejected}
    all_checks = baseline_checks.rename(columns={c: f"baseline__{c}" for c in baseline_checks.columns if c not in {"record_id", "flagged"}})
    all_checks = all_checks.rename(columns={"flagged": "baseline__flagged"})
    if args.checks:
        proposed, rejected = validate_rules(load_rules(args.checks), list(df.columns))
        profile_findings = assess_profile(proposed, df)
        proposed_checks = evaluate_rules(eval_df, proposed)
        comparisons["ai_proposed"] = {"aggregate": compute_metrics(eval_df, proposed_checks["flagged"]), "per_check": {rule["id"]: compute_metrics(eval_df, proposed_checks[rule["id"]]) for rule in proposed}}
        rejected_by_set["ai_proposed"] = rejected
        prefixed = proposed_checks.rename(columns={c: f"ai__{c}" for c in proposed_checks.columns if c not in {"record_id", "flagged"}}).rename(columns={"flagged": "ai__flagged"})
        all_checks = all_checks.merge(prefixed, on="record_id")
    else:
        comparisons["ai_proposed"] = {"status": "not_run", "reason": "No model-proposed checks file supplied"}
        rejected_by_set["ai_proposed"] = []
    family_results = {}
    for item in ledger.to_dict(orient="records"):
        rid = item["record_id"]
        family_results[item["defect_family"]] = {"record_id": rid, "expected_check_family": item["expected_check_family"], "human_baseline_detected": bool(baseline_checks.set_index("record_id").loc[rid, "flagged"]), "ai_proposed_detected": bool(all_checks.set_index("record_id").loc[rid, "ai__flagged"]) if "ai__flagged" in all_checks else None}
    out = ROOT / "outputs"
    out.mkdir(exist_ok=True)
    eval_df.to_csv(out / "evaluation_records.csv", index=False)
    ledger.to_csv(out / "defect_ledger.csv", index=False)
    all_checks.to_csv(out / "check_results.csv", index=False)
    result = {"comparisons": comparisons, "defect_family_analysis": family_results, "model_profile_findings": profile_findings}
    (out / "metrics.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    summary = {"source": str(source), "rows_in_clean_sample": len(df), "evaluation_rows": len(eval_df), "seed": args.seed, "rule_source": {"human_baseline": "data/baseline_checks.json", "ai_proposed": args.checks}, "accepted_rule_count": {"human_baseline": len(baseline), "ai_proposed": len(proposed) if args.checks else None}, "rejected_rules": rejected_by_set, "model_profile_findings": profile_findings, "generated_at_utc": datetime.now(timezone.utc).isoformat()}
    (out / "run_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps({"summary": summary, "metrics": result}, indent=2))


if __name__ == "__main__":
    main()
