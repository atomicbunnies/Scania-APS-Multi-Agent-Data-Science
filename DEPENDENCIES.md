# Development environment

The reference environment is Python 3.12 on macOS arm64. In the project root:

```sh
python3.12 -m venv .venv
.venv/bin/python -m pip install --only-binary=:all: -r requirements.txt
.venv/bin/python -m pip check
```

`requirements.txt` records the resolved reference environment. NumPy and pandas handle data, scikit-learn supplies pipelines and metrics, joblib saves fitted pipelines, threadpoolctl limits threads, and Matplotlib makes the figures. nbformat and the IPython/Jupyter packages support notebook execution. The lock includes macOS-specific dependencies and wheel availability may differ elsewhere. No external model API or GPU is needed for numerical replay. A new agent run uses the native Codex collaboration tools and the stage prompts under `workflow/roles/`.

Keep `data/raw` and `artifacts/private` local. The Phase 2 runner should read only the canonical training CSV and verify the training digest from `workflow/protocol.json`. A full archive integrity command can read the hold-out and should be excluded from a Phase 2 replay.

The following commands reproduce the numerical development stages. A fresh Codex execution additionally uses the specialist handoffs and critiques described in [the runbook](workflow/RUNBOOK.md).

```sh
.venv/bin/python -m unittest discover -s tests -v
.venv/bin/python -m src.guard src.data
.venv/bin/python -m src.guard src.modeling
.venv/bin/python -m src.guard src.verify_development
```

Run a numerical replay in a separate checkout to preserve the submitted run's artifact digests. Replaying development does not authorize the official evaluator or replace the independent agent verdict.
