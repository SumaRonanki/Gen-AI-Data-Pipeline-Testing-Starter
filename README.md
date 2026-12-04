# DATA 623: Generative AI for Data Pipeline Testing

A reproducible, safety-constrained benchmark for comparing human-authored data quality checks with checks proposed by a generative model. Model output is treated as untrusted JSON: only a small allowlist of declarative operations is accepted, and no generated code is evaluated.

## Current status

The project includes a frozen, reproducible 4,596-row sample from both sheets of UCI Online Retail II, a human baseline, raw local Ollama candidates, a separate reviewed candidate, nine controlled defects, same-set comparison metrics, a Streamlit demo, report, and presentation materials. The original raw model candidate caught 3 of 9 and flagged 529 clean records. The improved raw candidate caught 8 of 9 with zero clean-row alerts on this seeded benchmark. The separate reviewed candidate also catches 8 of 9 with zero alerts. Read [REPORT.md](REPORT.md) for results and limitations.

## Quick start

Requires Python 3.10+, pandas, openpyxl (for recreating the sample), and Streamlit (for the local demo). Install all listed packages with `python -m pip install -r requirements.txt`.

```powershell
python -m pip install -r requirements.txt
python -m pipeline profile
python -m pipeline run --checks data/submission_reviewed_checks.json --seed 623
streamlit run app.py
```

The run writes corrupted evaluation records, a defect label ledger, per-rule results, and aggregate metrics to `outputs/`. Re-running uses a fixed random seed and overwrites generated output files.

## Use a real data sample

The frozen sample is at `data/online_retail_ii_sample.csv`, and `scripts/sample_uci.py` recreates it from the downloaded source archive. Its source, sample method, row manifest, checksums, and edge-case counts are in `data/DATA_SOURCE.md`. In Streamlit, upload a different CSV (up to 5,000 rows) to enter custom-schema mode:

```powershell
python -m pipeline profile --input data/online_retail_ii_sample.csv
python -m pipeline run --input path\to\your_sample.csv --checks path\to\checks.json
```

For any uploaded CSV, the app creates a profile-based inventory across all columns and asks Ollama for up to 64 dataset-specific checks using the supported rule language. Every schema-valid, distinct model suggestion is executed alongside the profile checks; a rule is not silently removed just because it flags existing rows. The results show each rule, its rationale, how many rows it checked, and how many passed or failed. Profile warnings identify assumptions that conflict with observed values, and flagged rows can be downloaded. Review findings before treating them as actual business errors. The app also generates controlled synthetic defects for a repeatable mechanics comparison. For an evaluation against known issues already in the CSV, choose **Orders with known errors (labeled evaluation)**; its separate truth file is not sent to Ollama, and the results are scored against those labels without injecting extra errors. The orders example is a curated demonstration, not company production data. Run results are saved under a unique `model_study/ollama_runs/` folder so uploads do not overwrite the packaged Online Retail II benchmark. Synthetic scores cover only seeded patterns; they do not establish business correctness or general model performance.

Example CSVs to try in the app: `data/example_custom_mixed.csv` (text, numeric, dates, and booleans), `data/example_custom_sales.csv` (simple sales fields), `data/example_custom_missing_values.csv` (numeric/date fields with missing values), and `data/example_customer_feedback.csv` (ratings, comments, and dates).

## Generate and evaluate checks with Ollama

The Streamlit app discovers installed local Ollama models, sends the schema/profile/sample prompt to the selected model, saves the exact prompt, raw response, and model metadata under `model_study/ollama_runs/`, then compares accepted rules with the human baseline. Start the Ollama app/service and install the instructor-approved local model first. For example, if `llama3.2:1b` is the approved model and installed:

```powershell
ollama serve   # only if the Ollama service is not already running
ollama pull llama3.2:1b   # only if the approved model is not installed
streamlit run app.py
```

In the app, click **Run saved improved v3** for the fixed, measured candidate. Click **Generate and run Ollama rules** to ask the model for checks against the selected dataset. The same model may return the same answer for repeated identical prompts; each run receives a unique run ID so you can verify it completed. Alternatively, generate and preserve a candidate from the command line:

```powershell
python scripts/generate_ollama_checks.py --model llama3.2:1b
python -m pipeline run --checks model_study/ollama_runs/<new-run>/accepted_candidate.json --seed 623
```

The current generator uses a requirement-guided prompt and structured output that constrains column names and requires explicit missing-value behavior. The generated candidate remains raw model output and should still be reviewed.

`data/ollama_model_checks.json` is the improved v3 raw Ollama output. The earlier raw generations are preserved as `data/ollama_model_checks_v1.json` and `data/ollama_model_checks_v2.json`. `data/submission_reviewed_checks.json` is a separate evidence-based revision; do not attribute it to Ollama. The team said Ollama and Streamlit may be used; confirm that `llama3.2:1b` meets any specific model requirements.

The runner validates the exact schema and operation-specific arguments, reports rejected rules, and executes only accepted operations. Missing values fail type, range, and column-comparison checks; `not_null` separately checks required fields. A type check can explicitly set `allow_missing: true` for fields where absence is acceptable. The runner also warns when a generated rule conflicts with observed sample values. These warnings guide human review and do not silently remove model rules. It evaluates the model proposal and human baseline against the **same** clean/corrupted records in one run, saving separate result columns. Supported operations: `not_null`, `type`, `allowed_values`, `range`, `unique`, `max_null_fraction`, and `compare_columns`. Review the proposal and its rationale before treating it as an approved check.

### Compare repeated generations

Run several identical generations to see how consistent the model is. Each candidate and its outputs are saved in a separate folder under `model_study/repeatability/`; the primary recorded candidate is not overwritten.

```powershell
python scripts/repeatability_study.py --model llama3.2:1b --runs 3 --seed 623
```

Use `python scripts/build_submission.py` to run regression tests, rebuild the side-by-side comparison, score the reviewed candidate, and regenerate the presentation from the frozen local artifacts.

To score the saved primary candidate and all valid candidates in a repeatability folder under identical metrics and seed:

```powershell
python scripts/compare_saved_candidates.py --seed 623 --candidate repeat_02=model_study/repeatability/<study>/replicate_02/candidate.json
```

### Rule format

```json
{
  "version": 1,
  "checks": [
    {"id": "quantity_numeric", "op": "type", "column": "Quantity", "dtype": "numeric", "rationale": "Quantity should be numeric."},
    {"id": "price_nonnegative", "op": "range", "column": "Price", "min": 0, "rationale": "Unit prices should not be negative."}
  ]
}
```

The strict schema rejects unknown keys and operations, duplicate IDs, non-finite numeric bounds, and invalid value lists. `range` supports optional `min` and `max`; `compare_columns` supports only `gt`, `ge`, `lt`, `le`, and `eq`. No Python expressions, imports, SQL, or arbitrary code can run through a check.

## Outputs and metrics

- `outputs/defect_ledger.csv`: each injected record, modified column, defect type, and expected affected check families.
- `outputs/evaluation_records.csv`: clean sample plus controlled copies labeled by record ID.
- `outputs/check_results.csv`: record-level result for each baseline and (when provided) AI check, with separate prefixes.
- `outputs/metrics.json`: per-check and aggregate precision, recall, F1, false-alarm ratio, and defect-family coverage for both sets.
- `outputs/run_summary.json`: sample, rule acceptance, and run metadata.

Metrics use a record-level alert definition: a record is flagged if any rule fails. Precision is the share of flagged records labeled defective; recall is the share of defective records flagged; false-alarm ratio is the share of clean records flagged. These metrics reflect only the seeded defect families and do not establish production data quality. Run the rule-engine regression tests with `python -m unittest discover -s tests -v`.

## Project structure

```text
pipeline/       CLI, profiling, allowlist validator, defect injection, evaluation
data/           synthetic demo records, baseline checks, data-source notes
outputs/        reproducible generated benchmark artifacts
```

## Study checklist

- [x] Obtain the UCI dataset, record source/version details, sample at most 5,000 rows, and profile it.
- [x] Review and retain returns, cancellations, missing customer IDs/descriptions, and zero prices in the evaluation sample.
- [x] Implement a bounded JSON rule executor and a fixed human baseline.
- [x] Seed controlled defects and compare baseline, raw model, and reviewed candidate.
- [x] Record false alarms, missed defects, malformed model output, and model/data limitations.
- [x] Prepare the report, local demo, and presentation deck.
- [x] Generate and evaluate checks with a local Ollama model; prompt, response, and parameters are recorded.
- [ ] Both team members review, explain, and substantively own the submitted code under the course's AI-authorship rule.
- [ ] Confirm whether local Streamlit deployment satisfies the course's deployment expectation.

## Assignment rubric and presentation

See [RUBRIC_AND_PRESENTATION.md](RUBRIC_AND_PRESENTATION.md) for a commitment-to-evidence map, current limitations, a code walkthrough, and a suggested final presentation structure. It distinguishes the synthetic mechanics run from empirical UCI/model findings.

## Syllabus alignment and code ownership

See [COURSE_ALIGNMENT_AND_AUTHorship.md](COURSE_ALIGNMENT_AND_AUTHorship.md) before submitting. The supplied syllabus prohibits submitting a project that is simply code generated by prompting GenAI systems, while the assignment screenshot allows AI-assisted coding when the team can explain, test, and modify it. This project has been AI-assisted, so the team should follow the stricter syllabus language, seek instructor clarification as needed, and ensure the final implementation reflects work they understand and can substantively revise. The syllabus mentions deployment while the approved proposal excludes production deployment; confirm whether the proposal's CLI/notebook deliverable is sufficient.

## Reproducibility

The injector seed defaults to `623`; change it with `--seed`. The original synthetic fixture remains available at `data/demo_online_retail.csv` for offline mechanics exercises. The final `outputs/` use the UCI sample and the separate reviewed candidate. Side-by-side raw Ollama candidates and their scores are in `model_study/candidate_comparisons/`.
