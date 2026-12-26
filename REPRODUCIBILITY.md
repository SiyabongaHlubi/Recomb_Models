# Reproducibility and evidence status

This document clarifies the limits of the current repository. It describes what is present and what would need independent verification; it does not replace the main README, change the reported research, or assert that the published results have been independently reproduced.

## Current reproducibility status

| Component | Status at documentation review |
| --- | --- |
| Code and documentation | The public repository lists `scripts/`, `docs/`, and `experiments/`. Individual run inputs, outputs, and their completeness were not independently inspected for this documentation review. |
| Runtime | The README states Python 3.8+. This is a stated minimum, not a verified supported-version matrix. |
| Dependencies | [`requirements.txt`](requirements.txt) specifies lower-bound versions, not an exact reproducible environment or dependency lock. Different installations may resolve different versions. |
| Source attribution | The README credits [PLOS ONE article DOI 10.1371/journal.pone.0309391](https://doi.org/10.1371/journal.pone.0309391). Citation establishes attribution; it does not establish the origin or redistribution rights of every associated input or artifact. |
| Test evidence | No clean-install, test-suite, or end-to-end reproduction was performed in this documentation review. No passing CI result is asserted. |
| Licensing | The repository contains an existing MIT license. Third-party data, models, and associated artifacts are not automatically covered by that license; their terms require separate verification. |

## Distinguish two levels of reproduction

**Aggregate evidence review:** Given verified, licensed aggregate result tables, an independent reader can recompute descriptive summaries and compare them with the claims documented in the README and reports. This is an evidence-checking task, not a retraining or model evaluation reproduction. Establish the identity, provenance, and completeness of the result tables before drawing conclusions.

**Full scientific reproduction:** This has not been established by this review. The availability of all original inputs, exact run environment, random state, model artifacts, and execution provenance is not independently verified. Do not infer that these are complete from the presence of analysis reports. Do not label existing claims as validated unless supporting evidence has actually been checked.

## Safe aggregate validation checklist

1. Identify which existing aggregate table or report supports each headline claim, documenting its repository revision and artifact identifier. Do not substitute newly invented values for missing evidence.
2. Check table schema, row counts, missing values, duplicates and numeric ranges. Preserve the reported definitions, denominators and uncertainty; distinguish independent observations from repeated measurements.
3. Compare recomputed descriptive values against their cited reported values. Record matching and nonmatching claims, exact versus rounding differences, and missing evidence. A discrepancy should remain unresolved until its source is established.
4. For software verification, use small non-biological synthetic numeric fixtures with explicitly documented expected results. Such fixtures test reporting and arithmetic, not the original scientific conclusions.
5. Record the verified software/runtime versions from a clean test when performed. Until then, do not represent the current minimum-version requirement list as a lockfile or claim cross-platform compatibility.

## Data availability and provenance

The README references data and experiment folders, but the public root does not list a data directory at the reviewed revision. The availability, completeness, licensing, and redistribution permissions of research inputs and generated artifacts are **not verified here**. Do not upload, recreate, or redistribute additional datasets or model artifacts solely to satisfy this checklist. A documented availability or access limitation is more accurate than an unsupported reproducibility claim.

No additional datasets, model runs, aggregate metrics, test results, or licenses are introduced by this document.
