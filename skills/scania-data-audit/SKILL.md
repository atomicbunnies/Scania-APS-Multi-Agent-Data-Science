---
name: scania-data-audit
description: Audit approved tabular training data for integrity, class balance, missingness, and duplicate risks.
---

Verify the approved input digest before parsing. Recognize the APS class header after its preamble and the exact lowercase na marker. Keep every row and preserve original positional IDs. Report class counts and fingerprint identical predictors without the target. Keep repeated fingerprints together across partitions and report conflicting labels.

Create model-informing EDA from the fitting partition. Compare missingness across features and classes with denominators. Treat possible collection mechanisms as hypotheses. Cite the exact command and artifacts, and report data granularity and provenance limitations.
