---
name: scania-cost-modeling
description: Compare imbalanced binary classifiers using stratified folds, fit-local pipelines, and asymmetric decision cost.
---

Document class support and compare both constant decisions, logistic regression, and a compact boosting candidate. Track confusion counts and threshold-dependent and ranking metrics. Fit each complete pipeline only on its designated rows. Prefer class weighting to resampling for this benchmark.

Preregister minimum validation cost as the selection criterion. Sweep all distinct validation scores plus constant decisions. For equal costs prefer fewer false negatives, then the highest threshold. Report default-threshold and selected-threshold results. Freeze the pipeline fitted on the fitting partition together with the threshold selected on validation. Label all tuned validation scores selection evidence.

Adapted from Eric Wang's classification and model-evaluation skills. See the adjacent attribution notice.
