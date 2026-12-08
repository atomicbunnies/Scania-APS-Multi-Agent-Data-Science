# Scania APS failure triage

CMPE 255 · Data Mining · San José State University

## Executive summary

The project uses the [UCI APS Failure at Scania Trucks dataset](https://doi.org/10.24432/C51S51) to distinguish air-pressure-system component failures from other recorded failures. The benchmark charges 500 cost units for a missed APS fault and 10 for an unnecessary inspection. Four Codex specialists used reusable skills to audit the data, compare models, verify the results independently, and prepare an executed presentation notebook.

On the 12,000-row development validation split, class-weighted histogram gradient boosting had the lowest cost at **7,160**, compared with **100,000** for the majority-class baseline. At threshold **`0.08521845204385863`**, it detected 192 of 200 APS faults, missed 8, and flagged 316 other faults. These figures were used to choose the model and threshold. See the [executed notebook](Scania_APS.ipynb) and [development metrics](artifacts/development.json).

**Official test results:** Pending separate authorization. [Frozen evaluation configuration](artifacts/final-lock.json)

**Presentation video:** Pending recording and upload.

## Presentation and reproduction

- [Scania_APS.ipynb](Scania_APS.ipynb) is the presentation. Open the saved notebook in Colab with its outputs. The headings distinguish displayed source, synthetic demonstrations executed in the notebook, and results retained from the original development run.
- [Environment and replay instructions](DEPENDENCIES.md) cover obtaining and verifying the standalone training CSV, installing dependencies, recreating fitted models locally, and rebuilding the notebook from public artifacts.
- [Agent workflow](workflow/RUNBOOK.md) gives the native Codex role handoffs, the training-only commands, and the official release protocol. The [skills](skills/) and [role prompts](workflow/roles/) are included.
- [Pre-release quality review](workflow/PRE_RELEASE_REVIEW.md) explains the leakage controls, how the reviewer reconciled every preregistered candidate, and how the validation threshold was kept separate from the official hold-out. The [coordination record](artifacts/evidence/coordination.md) links to specialist-authored execution evidence. [Independent review](artifacts/evidence/stage-review.json)

## Sources and attribution

The UCI listing identifies the dataset as CC BY 4.0. The original files also carry Scania CV AB's GPL-3.0-or-later notice. The repository links to the upstream source and excludes the dataset from Git. The adapted modeling skill preserves the upstream MIT license and attribution. Emily2040's skills informed the methodology and were cited without copying their text. [UCI dataset and notices](https://archive.ics.uci.edu/dataset/421/aps+failure+at+scania+trucks) · [Skill attribution](skills/scania-cost-modeling/ATTRIBUTION.md) · [Reference review](PROJECT_PLAN.md#reference-review)
