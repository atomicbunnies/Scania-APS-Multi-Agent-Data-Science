---
name: scania-independent-review
description: Independently verify data, fit scope, metric reconciliation, and hold-out release gates for a binary classification run.
---

Inspect source and actual command outputs. Recompute cost from confusion counts and verify prediction coverage and the locked result. Require executable checks for duplicate isolation, disjoint indices, class support and proportions, feature/label separation, and fit scope. Use controlled synthetic negatives for acceptance checks. Never read the official hold-out or bundled archive during development review. Cite evidence for pass, revise, or stop and record any later recheck separately.
