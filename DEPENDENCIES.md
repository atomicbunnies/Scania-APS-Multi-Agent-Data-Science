# Environment and reproducibility

The verified development environment used Python 3.12 on macOS arm64. Install the pinned packages from the repository root. Wheel availability and numerical behavior may differ on another platform.

```sh
python3.12 -m venv .venv
.venv/bin/python -m pip install --only-binary=:all: -r requirements.txt
.venv/bin/python -m pip check
```

`requirements.txt` pins the reference environment, including its transitive dependencies. NumPy and pandas handle data, scikit-learn supplies pipelines and metrics, joblib saves fitted pipelines, Matplotlib renders figures, and IPython and nbformat execute and save the presentation. No GPU or external model API is required for the numerical or presentation commands.

## Get the official training CSV

Use this standalone UCI file to reproduce development. Its byte digest was checked against the Phase 2 manifest. This download retrieves only the training CSV. Preserve any existing original and verify a newly downloaded file before using it. [UCI dataset listing](https://archive.ics.uci.edu/dataset/421/aps+failure+at+scania+trucks)

```sh
set -e
mkdir -p data/raw
if [ ! -e data/raw/aps_failure_training_set.csv ]; then
    curl --fail --location --show-error \
        'https://archive.ics.uci.edu/ml/machine-learning-databases/00421/aps_failure_training_set.csv' \
        -o data/raw/aps_failure_training_set.csv.download
    awk '$2 == "data/raw/aps_failure_training_set.csv" {print $1 "  " $2 ".download"}' \
        data/checksums.sha256 | shasum -a 256 -c -
    mv data/raw/aps_failure_training_set.csv.download data/raw/aps_failure_training_set.csv
fi
awk '$2 == "data/raw/aps_failure_training_set.csv"' data/checksums.sha256 | shasum -a 256 -c -
```

## Reproduce or present

For a numerical replay, use a separate checkout. The following commands regenerate the audit, split manifest, fitted pipelines, predictions, and independent machine checks. The input guard permits only the verified training CSV. It operates within the Python process.

```sh
.venv/bin/python -m unittest discover -s tests -v
.venv/bin/python -m src.guard src.data
.venv/bin/python -m src.guard src.modeling
.venv/bin/python -m src.guard src.verify_development
```

Replay recreates the locally ignored `artifacts/private/splits.npz`, `models.joblib`, and `development-predictions.npz`. These commands do not reproduce the original agent sessions or guarantee the same byte hashes for recorded timings, evidence, or serialized models on another host. Preserve the original local fitted model and split manifest for the existing hold-out lock. A fresh numerical or agent run is a separate development record.

To rebuild the presentation using the published Phase 2 artifacts, run the following in an unmodified checkout with the improvements from this phase. The notebook builder uses the public source, protocol, skill instructions, aggregate evidence, and synthetic examples. It requires neither the raw data nor the fitted model file.

```sh
.venv/bin/python -m scripts.build_notebook
```

For a new specialist-agent execution, use the [runbook](workflow/RUNBOOK.md) in a Codex environment with native subagent collaboration enabled and an authenticated account. A person can run the numerical commands without Codex.

The original official evaluator was released once after explicit authorization and its verified aggregate output is published. Do not invoke it again: the local exclusive attempt marker records completion. The public final verifier can be inspected in `src/verify_official.py`, but exact replay requires the private frozen model snapshot and official CSV, which are intentionally excluded from Git.
