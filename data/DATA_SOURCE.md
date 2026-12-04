# Data source and sampling record

## UCI Online Retail II frozen sample

- Repository: [UCI Machine Learning Repository, Online Retail II](https://archive.ics.uci.edu/dataset/502/online%2Bretail%2Bii)
- Dataset DOI: 10.24432/C5CG6D
- Creator: Daqing Chen (2012)
- License: Creative Commons Attribution 4.0 International (CC BY 4.0)
- Retrieved: 2026-12-02
- Source archive: `online_retail_ii.zip`, containing `online_retail_II.xlsx`; SHA-256: `572E36277C2390FBFDE10664750731E0A86F55E33470D91919085F0408E67BFB`
- Workbook sheets: `Year 2009-2010` (525,461 data rows) and `Year 2010-2011` (541,910 data rows)
- Sampling script: `scripts/sample_uci.py`
- Random seed: 623; random reservoir sample: 2,000 rows per sheet
- Edge-case retention: up to 100 cancellation invoices, 100 negative-quantity rows, and 100 missing-customer-ID rows per sheet, using a category-specific reservoir and deduplicating against the random sample
- Frozen sample: `online_retail_ii_sample.csv`, 4,596 unique selected worksheet rows (2,298 per sheet; under the 5,000-row proposal cap)
- Row provenance: `online_retail_ii_sample_manifest.csv`
- Sample SHA-256: `7B87BC8161127DAB621EBA4FC2E53B805F49E23F0551962E7EB71592F14B5321`
- Manifest SHA-256: `49B31E9CEF0714DE65DB8FB4C85C14C1262B13FB25E7077164205131E4F72E50`

The sample includes 498 negative-quantity records, 456 invoices beginning with `C`, 1,156 missing customer IDs, 43 missing descriptions, 53 zero-price records, and 35 observed countries. These counts describe this selected sample, not the full population. The UCI documentation identifies C-prefixed invoice numbers as cancellations. Returns and missing customer IDs are retained as valid edge cases unless an explicit injected defect changes them.

## Synthetic mechanics fixture

`demo_online_retail.csv` is a small synthetic demonstration fixture for offline CLI exercises. It is not part of the empirical UCI benchmark and must not be described as empirical Online Retail II data.

## UCI Online Retail II acquisition record

Keep the downloaded source and frozen sample unchanged. The sample script is deterministic for the recorded seed and workbook; it scans the workbook in read-only mode. Record any changed sampling choices or team revisions separately. Do not silently remove edge cases.
