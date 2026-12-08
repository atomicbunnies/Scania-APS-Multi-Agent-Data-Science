# Pre-release quality review

The Phase 2 development result and its frozen evaluation lock remain the basis of the submission. The presentation needed visible implementation and stronger replay instructions. Phase 3 adds those from the existing source, evidence, and documentation.

| Assignment requirement | Evidence and status |
| --- | --- |
| Reusable skills and genuine specialist agents | Four role prompts and matching skills. Four native child tasks performed the data audit, modeling, independent critique, and initial reporting. The public records consist of specialist-authored commands and findings and a separate coordinator summary. Raw per-child event export was unavailable. [Skills](../skills/) · [Coordination record](../artifacts/evidence/coordination.md) |
| End-to-end data science workflow | Official training provenance, data quality, exploratory analysis, stratified development, model comparison, and controlled threshold selection are visible in the executed notebook. It displays relevant project source and executes small synthetic examples. [Notebook](../Scania_APS.ipynb) |
| Leakage controls, Pipeline, stratification | Independent checks covered disjoint indices and duplicate groups, class proportions, fit scope, feature schema, and the training-only input policy of the guarded processes. Anonymized predictors cannot establish truck-level or temporal independence. The guard audits Python open events and is not an OS sandbox. [Verifier output](../artifacts/evidence/verification.json) |
| Baselines and multiple metrics | Two constant baselines, two logistic variants, and two boosting variants used the same validation split. Reported diagnostics include accuracy, precision, recall, F1, ROC-AUC, average precision, confusion counts, and cost. [Development metrics](../artifacts/development.json) |
| Honest official hold-out | The release requires separate approval for the locked fitted models and thresholds. Validation doubled as the model and threshold selection set. Official results are pending. [Evaluation lock](../artifacts/final-lock.json) |
| Critiques, verification, and corrections | The actual audit rejected two valid short predictor names before the parser was corrected. A synthetic fixture exposed a grouped-stratification issue. Corrected checks, the independent critique, and numerical warning evidence remain available. [Parser attempt](../artifacts/evidence/stage-data-attempt-1.json) · [Grouped-split recheck](../artifacts/evidence/data-split-correction.json) · [Independent review](../artifacts/evidence/stage-review.json) |
| Detailed report and executive summary | The README summarizes the selected development policy. The notebook includes the workflow, skill instructions, actual results, charts, limitations, and a roughly 15-minute presentation path. [Executive summary](../README.md#executive-summary) |
| Public repository and video | The repository contains the source, executed notebook, curated evidence, reference environment, and replay instructions. Video and final results remain pending. [Repository](https://github.com/atomicbunnies/Scania-APS-Multi-Agent-Data-Science) |

## How the checks constrain model selection

- The approved pipelines fit the original fitting rows in each split. The reviewer checked the ordered steps of the retained pipelines and the recorded fit-scope digests. The weighted candidates address class imbalance without resampling. Feature checks keep the target outside the ordered predictor list.
- The candidate list, primary cost, and threshold tie rules were recorded in the protocol before the model run. The reviewer reconciled all six candidates and all 30 candidate-fold score sets, including the two constant baselines. Official evaluation remains separate from the validation data used for model and threshold selection.
- The notebook checks the reported cost for every candidate against both its confusion counts and the independent review totals. It displays the training parser failure and synthetic split failures alongside their successful rechecks. Agent record names and observed command exits identify the historical handoffs. [Protocol](protocol.json) · [Verifier output](../artifacts/evidence/verification.json) · [Execution records](../artifacts/evidence/coordination.md)

## Numerical warnings and the lock

The observed matrix-multiplication warnings came from the logistic variants. The independent calculation matched their saved development probabilities within eight quadrillionths (`8 × 10⁻¹⁵`). Alternate rounding changed no development decisions for the frozen logistic benchmark. It changed one boundary decision for the missing-indicator variant, which is outside the final panel. The winning boosting pipeline emitted no captured estimator warnings in the development record. This investigation supports keeping the current model and threshold. The warning cause and official-panel behavior have not been evaluated. [Numerical diagnostic](../artifacts/evidence/model-logistic-numerical-check.json) · [Independent review](../artifacts/evidence/stage-review.json)

The fitted models, per-row data, and raw inputs remain ignored by Git. A clean checkout can rebuild the presentation from public files and recreate a separate numerical run after downloading the verified training CSV. It cannot authorize or recreate this submission's original lock from public artifacts alone. Keep the original local snapshot for the later authorized score. [Reproduction instructions](../DEPENDENCIES.md)

## Phase 3 verification

The 23 existing tests passed in an isolated copy of the public files. The same copy rebuilt and validated the notebook without raw data or fitted models. The notebook has 15 numbered code cells, nine embedded tables, and four inspected figures. Its displayed costs and threshold agree with the original development and review records. The dependency resolver found all 53 pinned distributions for the reference environment, and the standalone UCI training CSV matched the manifest.

All 19 inputs named in the original lock matched their recorded digests. The lock retained SHA-256 `ee6ec7fb1e002b6cd97ba8ff9f9eca75edbad1661d7514d71ecda9c89c4e3377`. This phase used reporting and synthetic checks. It did not open the hold-out or its archive, refit models, or rerun the original comparison.
