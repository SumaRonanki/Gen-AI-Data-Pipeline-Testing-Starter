"""Local Streamlit demo with optional Ollama-generated rule proposals."""
from __future__ import annotations

import json
import hashlib
import re
from datetime import datetime
from pathlib import Path

import pandas as pd
import streamlit as st

from pipeline.benchmark import compute_metrics, inject_defects, is_retail_schema, prepare_labeled_evaluation, profile, profile_starter_rules
from pipeline.ollama_client import OllamaError, generate_rule_json, list_models
from pipeline.prompting import build_prompt
from pipeline.rules import assess_profile, combine_profile_and_model_rules, evaluate_rule, evaluate_rules, load_rules, normalize_model_candidate, validate_rules

ROOT = Path(__file__).resolve().parent
SAMPLE = ROOT / "data" / "online_retail_ii_sample.csv"
DEMO = ROOT / "data" / "demo_online_retail.csv"
BASELINE = ROOT / "data" / "baseline_checks.json"
RECORDED_MODEL = ROOT / "data" / "ollama_model_checks.json"
REFERENCE_CHECKS = ROOT / "data" / "labeled_orders_reference_checks.json"
DEMO_DATASETS = {
    "Online Retail II (fixed study)": (SAMPLE if SAMPLE.exists() else DEMO, None),
    "Mixed orders (profile demo)": (ROOT / "data" / "example_custom_mixed.csv", None),
    "Sales (profile demo)": (ROOT / "data" / "example_custom_sales.csv", None),
    "Missing values (profile demo)": (ROOT / "data" / "example_custom_missing_values.csv", None),
    "Customer feedback (profile demo)": (ROOT / "data" / "example_customer_feedback.csv", None),
    "Orders with known errors (labeled evaluation)": (ROOT / "data" / "labeled_orders_demo.csv", ROOT / "data" / "labeled_orders_truth.csv"),
}

st.set_page_config(page_title="DATA 623 Pipeline Check Generator", page_icon="🔎", layout="wide")
st.title("Generative AI for Data Pipeline Testing")
st.caption("DATA 623 · local Ollama model · safe JSON checks · reproducible benchmark")

st.sidebar.header("Local Ollama")
base_url = st.sidebar.text_input("Ollama address", value="http://localhost:11434")
if st.sidebar.button("Refresh local models") or "ollama_models" not in st.session_state or st.session_state.get("ollama_base") != base_url:
    try:
        st.session_state["ollama_models"] = list_models(base_url)
        st.session_state["ollama_error"] = None
        st.session_state["ollama_base"] = base_url
    except OllamaError as exc:
        st.session_state["ollama_models"] = []
        st.session_state["ollama_error"] = str(exc)
        st.session_state["ollama_base"] = base_url

models = st.session_state.get("ollama_models", [])
if models:
    selected_model = st.sidebar.selectbox("Installed model", models)
    st.sidebar.success(f"Found {len(models)} local model(s)")
else:
    selected_model = None
    st.sidebar.warning("No local models found. Start Ollama, install an instructor-approved model, then refresh.")
    st.sidebar.caption("Typical setup: `ollama serve`, then `ollama pull <approved-model>`")
    if st.session_state.get("ollama_error"):
        st.sidebar.caption(st.session_state["ollama_error"])

st.info("Model suggestions are treated as untrusted JSON. Only allowlisted checks run; arbitrary model-generated code is never executed.")

demo_choice = st.selectbox("Choose a demo CSV", list(DEMO_DATASETS))
uploaded = st.file_uploader("Or upload your own CSV (maximum 5,000 rows)", type=["csv"])
truth_labels = None
truth_path = None
if uploaded is not None:
    data = pd.read_csv(uploaded)
    data_label = uploaded.name
    truth_upload = st.file_uploader("Optional: upload a matching truth-label CSV", type=["csv"], help="For a labeled evaluation, include record_id, is_error, defect_family, expected_check_family, and column. Truth labels are not sent to Ollama.")
    if truth_upload is not None:
        truth_labels = pd.read_csv(truth_upload)
else:
    default_path, truth_path = DEMO_DATASETS[demo_choice]
    data = pd.read_csv(default_path)
    data_label = default_path.name
    if truth_path is not None:
        truth_labels = pd.read_csv(truth_path)
if len(data) > 5000:
    st.error(f"This file has {len(data):,} rows. The proposal limits the working sample to 5,000.")
    st.stop()

# Do not leave results from the previous CSV visible after the user switches files.
truth_fingerprint = truth_labels.to_csv(index=False) if truth_labels is not None else ""
data_fingerprint = hashlib.sha256((data_label + "\n" + data.to_csv(index=False) + "\n" + truth_fingerprint).encode("utf-8")).hexdigest()
if st.session_state.get("benchmark_data_fingerprint") != data_fingerprint:
    st.session_state.pop("benchmark", None)
    st.session_state["benchmark_data_fingerprint"] = data_fingerprint

retail_mode = is_retail_schema(data)
if truth_labels is not None:
    try:
        prepare_labeled_evaluation(data, truth_labels)
    except ValueError as exc:
        st.error(f"Could not load the truth labels: {exc}")
        st.stop()
    st.success("Labeled evaluation selected: the app will score the existing CSV rows against a separate ground-truth file. It will not inject additional errors.")
if uploaded is not None and not retail_mode:
    st.info("Custom CSV mode: rules also consider likely identifiers, clearly named nonnegative measures, and small observed categories. These are sample-based assumptions for review, not confirmed business rules.")

with st.expander("Data profile", expanded=False):
    report = profile(data)
    st.write(f"**Rows:** {report['rows']:,} · **Columns:** {len(report['columns'])} · **Input:** {data_label}")
    st.json(report)

st.subheader("Compare checks")
seed = st.number_input("Defect injection seed", value=623, min_value=0, step=1)
col1, col2 = st.columns(2)
with col1:
    if truth_labels is not None and uploaded is None and demo_choice == "Orders with known errors (labeled evaluation)":
        baseline_label = "Reviewed reference checks"
        baseline_payload = load_rules(REFERENCE_CHECKS)
    elif retail_mode:
        baseline_label = "Human baseline"
        baseline_payload = load_rules(BASELINE)
    else:
        baseline_label = "Profile-based starter checks"
        baseline_payload = profile_starter_rules(data)
    st.markdown(f"**{baseline_label}**")
    st.write(f"{len(baseline_payload['checks'])} checks")
    if not retail_mode and truth_labels is None:
        st.caption("Builds a check inventory across every column plus cautious identifier, nonnegative-measure, and small-category patterns.")
    elif truth_labels is not None:
        st.caption("These checks are documented for the labeled orders example; the label file is kept separate from the data sent to Ollama.")
with col2:
    st.markdown("**Model rule set**")
    if retail_mode:
        st.caption("Saved v3 reuses the fixed Online Retail II candidate. Fresh Ollama asks the model to generate a candidate for this retail data; it may repeat a previous answer.")
    else:
        st.caption("The starter set profiles every column. Fresh Ollama can propose up to 64 additional checks; valid distinct suggestions are all run, and uncertain assumptions are marked for review.")


def persist_result(ai_payload: dict, prompt_text: str, raw_response: str, model_name: str, baseline_payload: dict, clean_data: pd.DataFrame, run_seed: int, starter_label: str, use_primary_outputs: bool, normalization_notes: list[dict], truth_labels: pd.DataFrame | None = None):
    labeled_mode = truth_labels is not None
    eval_df, ledger = prepare_labeled_evaluation(clean_data, truth_labels) if labeled_mode else inject_defects(clean_data, run_seed)
    b_rules, b_rejected = validate_rules(baseline_payload, list(clean_data.columns))
    a_rules, a_rejected = validate_rules(ai_payload, list(clean_data.columns))
    hybrid_payload, hybrid_notes = ({"version": 1, "checks": b_rules}, []) if labeled_mode else combine_profile_and_model_rules(b_rules, a_rules, clean_data)
    hybrid_rules, hybrid_rejected = validate_rules(hybrid_payload, list(clean_data.columns))
    b_out = evaluate_rules(eval_df, b_rules)
    a_out = evaluate_rules(eval_df, a_rules)
    hybrid_out = evaluate_rules(eval_df, hybrid_rules)
    use_hybrid = not labeled_mode and not is_retail_schema(clean_data) and not model_name.startswith("Profile-based")
    live_rules = hybrid_rules if use_hybrid else (b_rules if model_name.startswith(("Profile-based", "Reviewed reference")) else a_rules)
    profile_findings = [] if model_name.startswith("Profile-based") else assess_profile(live_rules, clean_data)

    def flagged_input_rows(rules: list[dict]) -> tuple[pd.DataFrame, str]:
        out = evaluate_rules(clean_data, rules)
        positions = [index for index, flagged in enumerate(out["flagged"].tolist()) if flagged]
        findings = clean_data.iloc[positions].copy()
        row_name = "csv_row"
        while row_name in findings.columns:
            row_name = f"_{row_name}"
        failed_name = "failed_checks"
        while failed_name in findings.columns or failed_name == row_name:
            failed_name = f"_{failed_name}"
        findings.insert(0, row_name, [position + 2 for position in positions])
        check_ids = [rule["id"] for rule in rules]
        findings[failed_name] = [", ".join(rule_id for rule_id in check_ids if bool(out.iloc[position][rule_id])) for position in positions]
        return findings, row_name

    live_findings, live_row_label = flagged_input_rows(live_rules)
    live_checks = evaluate_rules(clean_data, live_rules)
    live_rule_audit = []
    for rule in live_rules:
        failures = int(live_checks[rule["id"]].sum())
        live_rule_audit.append({**rule, "rows_checked": len(clean_data), "rows_failed": failures, "rows_passed": len(clean_data) - failures})
    live_rule_audit = pd.DataFrame(live_rule_audit)
    raw_model_findings, model_row_label = flagged_input_rows(a_rules)
    if use_hybrid:
        model_extra_findings = raw_model_findings[~raw_model_findings[model_row_label].isin(live_findings[live_row_label])].copy()
    else:
        model_extra_findings = raw_model_findings.iloc[0:0].copy()
    b_metrics = {"aggregate": compute_metrics(eval_df, b_out["flagged"]), "per_check": {rule["id"]: compute_metrics(eval_df, b_out[rule["id"]]) for rule in b_rules}}
    a_metrics = {"aggregate": compute_metrics(eval_df, a_out["flagged"]), "per_check": {rule["id"]: compute_metrics(eval_df, a_out[rule["id"]]) for rule in a_rules}}
    flagged_b = b_out.set_index("record_id")["flagged"]
    flagged_a = a_out.set_index("record_id")["flagged"]
    family_analysis = {}
    family_coverage = []
    for row in ledger.to_dict(orient="records"):
        rid = row["record_id"]
        combined_flags = hybrid_out.set_index("record_id")["flagged"]
        detected = {"record_id": rid, "defect_family": row["defect_family"], "expected_check_family": row["expected_check_family"], "starter_detected": bool(flagged_b.loc[rid]), "ai_proposed_detected": bool(flagged_a.loc[rid]), "hybrid_detected": bool(combined_flags.loc[rid])}
        family_analysis[row["defect_family"]] = detected
        family_coverage.append(detected)
    comparison_data = {"starter_checks": b_metrics, "model_proposed": a_metrics}
    if not is_retail_schema(clean_data) and not labeled_mode:
        comparison_data["combined_profile_and_model"] = {"aggregate": compute_metrics(eval_df, hybrid_out["flagged"]), "per_check": {rule["id"]: compute_metrics(eval_df, hybrid_out[rule["id"]]) for rule in hybrid_rules}}
    comparison = {"comparisons": comparison_data, "defect_family_analysis": family_analysis, "hybrid_review": hybrid_notes}
    combined = b_out.rename(columns={c: f"starter__{c}" for c in b_out.columns if c != "record_id"}).merge(a_out.rename(columns={c: f"ai__{c}" for c in a_out.columns if c != "record_id"}), on="record_id").merge(hybrid_out.rename(columns={c: f"hybrid__{c}" for c in hybrid_out.columns if c != "record_id"}), on="record_id")
    stamp = datetime.now().astimezone().strftime("%Y%m%d_%H%M%S_%f")
    safe_model = re.sub(r"[^A-Za-z0-9_.-]+", "_", model_name)[:60] or "recorded_example"
    run_dir = ROOT / "model_study" / "ollama_runs" / f"{stamp}_{safe_model}"
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "prompt.txt").write_text(prompt_text, encoding="utf-8")
    (run_dir / "raw_response.txt").write_text(raw_response, encoding="utf-8")
    (run_dir / "accepted_candidate.json").write_text(json.dumps(ai_payload, indent=2), encoding="utf-8")
    (run_dir / "candidate_normalization.json").write_text(json.dumps({"model_candidate": normalization_notes, "hybrid_review": hybrid_notes}, indent=2), encoding="utf-8")
    is_generated = not model_name.startswith(("Recorded", "Saved", "Profile-based", "Reviewed reference"))
    run_kind = "new_experimental_generation" if is_generated else ("profile_starter_evaluation" if model_name.startswith("Profile-based") else "labeled_reference_evaluation" if model_name.startswith("Reviewed reference") else "saved_candidate_evaluation")
    provider = "Ollama local" if is_generated else ("Dataset profile" if run_kind == "profile_starter_evaluation" else "Reviewed reference rules" if run_kind == "labeled_reference_evaluation" else "Recorded local Ollama candidate")
    meta = {"run_id": stamp, "provider": provider, "model": model_name, "address": base_url if is_generated else None, "generated_at_local": datetime.now().astimezone().isoformat(), "temperature": 0.1 if is_generated else None, "num_predict": 2048 if is_generated else None, "num_ctx": 4096 if is_generated else None, "seed": run_seed, "data_source": data_label, "evaluation_mode": "labeled_ground_truth" if labeled_mode else "seeded_synthetic", "clean_rows": len(clean_data), "truth_error_rows": int(eval_df["is_defective"].sum()) if labeled_mode else None, "accepted_check_count": len(a_rules), "combined_check_count": len(hybrid_rules), "uploaded_rows_flagged": len(live_findings), "ollama_only_uploaded_rows_flagged": len(raw_model_findings), "rejected_checks": a_rejected, "candidate_normalization_count": len(normalization_notes), "run_kind": run_kind}
    (run_dir / "metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    # Keep arbitrary uploaded-data runs isolated; never replace the packaged
    # Online Retail II benchmark outputs with results from a user's file.
    out = ROOT / "outputs" if use_primary_outputs and is_retail_schema(clean_data) else run_dir / "outputs"
    out.mkdir(exist_ok=True)
    eval_df.to_csv(out / "evaluation_records.csv", index=False)
    ledger.to_csv(out / "defect_ledger.csv", index=False)
    combined.to_csv(out / "check_results.csv", index=False)
    (out / "metrics.json").write_text(json.dumps(comparison, indent=2), encoding="utf-8")
    live_findings.to_csv(out / "uploaded_data_findings.csv", index=False)
    raw_model_findings.to_csv(out / "ollama_candidate_findings.csv", index=False)
    (out / "run_summary.json").write_text(json.dumps({**meta, "rule_source": model_name, "starter_checks_rejected": b_rejected, "rejected_rules": a_rejected}, indent=2), encoding="utf-8")
    metrics = {starter_label: b_metrics["aggregate"]}
    rejected = {starter_label: b_rejected}
    if run_kind not in {"profile_starter_evaluation", "labeled_reference_evaluation"}:
        metrics["Model proposal"] = a_metrics["aggregate"]
        rejected["Model proposal"] = a_rejected
    if not is_retail_schema(clean_data) and not labeled_mode:
            metrics["Combined profile + Ollama"] = compute_metrics(eval_df, hybrid_out["flagged"])
            rejected["Combined profile + Ollama"] = hybrid_rejected
    starter_types = {(rule.get("column"), rule.get("dtype"), rule.get("allow_missing")) for rule in b_rules if rule["op"] == "type"}
    model_types = {(rule.get("column"), rule.get("dtype"), rule.get("allow_missing")) for rule in a_rules if rule["op"] == "type"}
    agreement_total = len(starter_types | model_types)
    type_agreement = {"matched": len(starter_types & model_types), "total": agreement_total, "fraction": len(starter_types & model_types) / agreement_total if agreement_total else 0.0}
    return {"eval": eval_df, "ledger": ledger, "ai": a_out, "hybrid": hybrid_out, "metrics": metrics, "rejected": rejected, "profile_findings": profile_findings, "run_dir": str(run_dir), "run_id": meta["run_id"], "run_kind": run_kind, "labeled_mode": labeled_mode, "combined": combined, "starter_label": starter_label, "starter_rules": b_rules, "model_rules": a_rules, "hybrid_rules": hybrid_rules, "hybrid_notes": hybrid_notes, "normalization_notes": normalization_notes, "type_agreement": type_agreement, "family_coverage": family_coverage, "uploaded_findings": live_findings, "model_findings": raw_model_findings, "model_extra_findings": model_extra_findings, "live_rules": live_rules, "live_rule_audit": live_rule_audit}


saved_col, fresh_col = st.columns(2)
run_saved = saved_col.button("Run saved improved v3", type="primary", disabled=not retail_mode, help="The saved v3 rules were written for the Online Retail II dataset.")
run_starter = saved_col.button("Run reference checks" if truth_labels is not None else "Run profile-based starter checks", disabled=retail_mode and truth_labels is None, help="Evaluates the documented rules on the labeled order rows." if truth_labels is not None else "Tests data types and applicable identifier, range, and category heuristics.")
run_fresh = fresh_col.button("Generate and run Ollama rules", disabled=not selected_model, help="Asks the local model for up to 24 dataset-specific checks, then runs every valid distinct check.")

if run_saved or run_starter or run_fresh:
    st.session_state.pop("benchmark", None)
    normalization_notes = []
    try:
        with st.spinner("Running the saved v3 comparison..." if run_saved else "Scoring dataset-specific starter checks..." if run_starter else "Ollama is generating and scoring a fresh candidate..."):
            if run_saved:
                payload = load_rules(RECORDED_MODEL)
                response_text = json.dumps(payload, indent=2)
                prompt_text = "Saved Ollama v3 candidate; no new model generation in this run."
                model_name = "Saved Ollama v3 candidate"
            elif run_starter:
                payload = baseline_payload
                response_text = json.dumps(payload, indent=2)
                prompt_text = "No model request. The complete profile-based check inventory was derived from the CSV's columns and observed patterns."
                model_name = "Reviewed reference checks" if baseline_label == "Reviewed reference checks" else "Profile-based starter checks"
            else:
                prompt_text = build_prompt(data)
                type_rule_minimum = max(1, sum(rule["op"] == "type" for rule in baseline_payload["checks"])) if not retail_mode else 1
                retail_ops = {"not_null", "type", "range"} if retail_mode else None
                response_text = generate_rule_json(selected_model, prompt_text, base_url, columns=list(data.columns), allowed_ops=retail_ops, min_checks=type_rule_minimum)
                payload, normalization_notes = normalize_model_candidate(json.loads(response_text))
                model_name = selected_model
            result = persist_result(payload, prompt_text, response_text, model_name, baseline_payload, data, int(seed), baseline_label, uploaded is None, normalization_notes, truth_labels)
        st.session_state["benchmark"] = result
        if result["run_kind"] == "saved_candidate_evaluation":
            st.success(f"Saved v3 comparison finished. No new Ollama output was generated. Run record: `{result['run_dir']}`")
        elif result["run_kind"] == "labeled_reference_evaluation":
            st.success(f"Reference checks scored against the separate ground-truth labels. Run record: `{result['run_dir']}`")
        elif run_starter:
            st.success(f"Profile-based starter comparison finished. Check details and results were saved in `{result['run_dir']}`")
        else:
            st.success(f"Fresh Ollama generation finished. The raw response and any ID cleanup are saved in `{result['run_dir']}`")
    except (OllamaError, json.JSONDecodeError, ValueError, KeyError, TypeError) as exc:
        st.error(f"Could not complete this run: {exc}")

if "benchmark" in st.session_state:
    result = st.session_state["benchmark"]
    st.subheader("Results")
    source_label = ("saved improved Ollama v3" if result["run_kind"] == "saved_candidate_evaluation" else "profile-based starter checks" if result["run_kind"] == "profile_starter_evaluation" else "reviewed reference checks" if result["run_kind"] == "labeled_reference_evaluation" else "fresh Ollama generation (experimental; may repeat the same response)")
    comparison_label = ("Profile-based starter checks only" if result["run_kind"] == "profile_starter_evaluation" else "Labeled-data reference evaluation" if result["run_kind"] == "labeled_reference_evaluation" else f"Compared {result['starter_label']} with {source_label}")
    st.caption(f"CSV: `{data_label}` · {comparison_label} · run ID `{result['run_id']}`")
    if result["normalization_notes"]:
        st.info(f"The model repeated some rule IDs or exact rules. The app repaired only duplicate/missing IDs and removed exact duplicate rules ({len(result['normalization_notes'])} cleanup action(s)); it did not change rule operations or arguments. The original response remains saved unchanged.")
    if result.get("labeled_mode"):
        st.info(f"Labeled evaluation: rules were checked against {int(result['eval']['is_defective'].sum())} known-error rows in the original CSV. No extra defects were inserted, and the truth-label file was not sent to Ollama.")
    elif result["run_kind"] == "profile_starter_evaluation":
        st.info("This result did not use Ollama. It tested the app's full profile-based check inventory against synthetic examples of common data issues. Choose **Generate and run Ollama rules** to add model-proposed checks.")
    elif not retail_mode and result["run_kind"] == "new_experimental_generation":
        agreement = result["type_agreement"]
        st.metric("Ollama vs starter type-rule agreement", f"{agreement['fraction']:.0%}", f"{agreement['matched']} of {agreement['total']} distinct type rules match")
    metric_df = pd.DataFrame(result["metrics"]).T
    st.dataframe(metric_df[["precision", "recall", "f1", "false_alarm_ratio", "true_positive", "false_positive", "false_negative"]].style.format({"precision": "{:.4f}", "recall": "{:.3f}", "f1": "{:.4f}", "false_alarm_ratio": "{:.3f}"}), use_container_width=True)
    metric_name = "Combined profile + Ollama" if "Combined profile + Ollama" in result["metrics"] else ("Model proposal" if "Model proposal" in result["metrics"] else result["starter_label"])
    scored_metric = result["metrics"][metric_name]
    cards = st.columns(4)
    cards[0].metric("Known errors caught" if result.get("labeled_mode") else "Seeded errors caught", f"{scored_metric['true_positive']}/{scored_metric['true_positive'] + scored_metric['false_negative']}")
    cards[1].metric("False alerts", f"{scored_metric['false_positive']:,}")
    cards[2].metric("Precision", f"{scored_metric['precision']:.1%}")
    cards[3].metric("Recall", f"{scored_metric['recall']:.1%}")
    if scored_metric["false_alarm_ratio"] > 0.05:
        if retail_mode:
            st.warning(f"This candidate flagged {scored_metric['false_positive']:,} clean rows ({scored_metric['false_alarm_ratio']:.1%} false-alarm ratio). Treat it as experimental and compare it with the saved v3 candidate before using its rules.")
        else:
            st.warning(f"This candidate flagged {scored_metric['false_positive']:,} clean rows ({scored_metric['false_alarm_ratio']:.1%} false-alarm ratio). Review the flagged rows and rules before using this experimental result.")
    if result["run_kind"] == "new_experimental_generation" and "Combined profile + Ollama" in result["metrics"]:
        st.info("The combined score starts with profile checks and adds every valid, nonduplicate Ollama check. A rule that flags existing rows is kept so it can find real problems; review warnings explain uncertain assumptions.")
    model_only = result["metrics"].get("Model proposal")
    if model_only and model_only["false_alarm_ratio"] > 0.05:
        clean_label = "ground-truth clean rows" if result.get("labeled_mode") else "rows labeled clean in the synthetic benchmark"
        st.warning(f"Ollama by itself flagged {model_only['false_positive']:,} {clean_label} ({model_only['false_alarm_ratio']:.1%} false-alarm ratio). Review its rules before using them.")
    if result["run_kind"] == "new_experimental_generation" and model_only and model_only["true_positive"] == 0:
        st.error("Ollama alone caught none of the inserted test errors in this run. The combined checks below provide a profile-based fallback; review the raw model rules separately.")
    elif result["run_kind"] == "saved_candidate_evaluation":
        st.success("This is the saved improved v3 benchmark candidate.")
    st.write("**Profile review warnings**")
    if result["profile_findings"]:
        st.dataframe(pd.DataFrame(result["profile_findings"]), use_container_width=True)
    else:
        st.success("No obvious conflicts with values in the selected CSV.")
    st.write("**Rejected suggestions**")
    st.json(result["rejected"])
    st.write("**Rules actually run against your CSV**")
    st.caption("Every row below is one allowlisted check that ran. `rows_checked`, `rows_passed`, and `rows_failed` are counted on the original file. Read the rationale and review warnings before calling a flagged row an error. Supported check types include data type, required value, uniqueness, numeric range, allowed values, missing-value rate, and column comparison.")
    rule_count_cols = st.columns(2)
    rule_count_cols[0].metric("Checks run on this CSV", len(result["live_rules"]))
    rule_count_cols[1].metric("Accepted Ollama checks", len(result["model_rules"]) if result["run_kind"] == "new_experimental_generation" else "—")
    if not result["live_rule_audit"].empty:
        st.dataframe(result["live_rule_audit"], use_container_width=True, hide_index=True)
    else:
        st.warning("No valid checks were available in this result. See the rejected suggestions above, or generate another candidate.")
    if "Combined profile + Ollama" in result["metrics"]:
        st.write("**Model-only proposed checks**")
        st.caption("The model's independent proposal is shown separately from the full rule set above.")
        if result["hybrid_notes"]:
            st.dataframe(pd.DataFrame(result["hybrid_notes"]), use_container_width=True, hide_index=True)
        st.dataframe(pd.DataFrame(result["model_rules"]), use_container_width=True, hide_index=True)
    if not retail_mode:
        st.write("**Issues flagged in the uploaded CSV**")
        st.caption("This section checks the original rows. It is separate from the synthetic benchmark above. Findings are rule violations to review, not automatically confirmed business errors.")
        if result["uploaded_findings"].empty:
            st.success("These rules did not flag any original rows.")
        else:
            st.warning(f"The current rule set flagged {len(result['uploaded_findings']):,} original row(s). Review before treating them as errors.")
            st.dataframe(result["uploaded_findings"], use_container_width=True, hide_index=True)
        if not result["model_findings"].empty:
            st.write("**Rows flagged by Ollama-only rules**")
            st.dataframe(result["model_findings"], use_container_width=True, hide_index=True)
    st.write("**Known error label ledger**" if result.get("labeled_mode") else "**Synthetic defect label ledger**")
    st.dataframe(result["ledger"], use_container_width=True)
    st.write("**Detection by known-error family**" if result.get("labeled_mode") else "**Detection by seeded error family**")
    st.dataframe(pd.DataFrame(result["family_coverage"]), use_container_width=True, hide_index=True)
    st.download_button("Download record-level results", result["combined"].to_csv(index=False).encode("utf-8"), file_name="record_level_results.csv", mime="text/csv")
    st.download_button("Download defect ledger", result["ledger"].to_csv(index=False).encode("utf-8"), file_name="defect_ledger.csv", mime="text/csv")
    if not retail_mode:
        st.download_button("Download flagged rows from uploaded CSV", result["uploaded_findings"].to_csv(index=False).encode("utf-8"), file_name="uploaded_data_findings.csv", mime="text/csv")
        st.download_button("Download Ollama-only flagged rows", result["model_findings"].to_csv(index=False).encode("utf-8"), file_name="ollama_candidate_findings.csv", mime="text/csv")

st.divider()
st.caption("Synthetic benchmark metrics cover only seeded defect families. In labeled evaluation mode, metrics use the separate known-error labels. Neither score proves every real-world error was found; sample-derived business assumptions need review.")
