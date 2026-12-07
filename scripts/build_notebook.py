"""Build and execute the training-only notebook in a fresh IPython process."""

import hashlib
import json
import os
import tempfile
import time
from base64 import b64decode
from pathlib import Path
from textwrap import dedent

import nbformat as nbf
from IPython.core.interactiveshell import InteractiveShell
from IPython.utils.capture import capture_output
from traitlets.config import Config


ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS = ROOT / "artifacts"
NOTEBOOK = ROOT / "Scania_APS.ipynb"


def make_notebook():
    cells = []
    code_count = 0

    def narrative(markdown):
        cells.append(nbf.v4.new_markdown_cell(dedent(markdown).strip()))

    def code(source):
        nonlocal code_count
        code_count += 1
        cells.append(nbf.v4.new_code_cell(f"# [{code_count}]\n{dedent(source).strip()}"))

    narrative("""
    # Scania APS failure triage

    **CMPE 255 · Data Mining · Development results**

    The task is to distinguish air-pressure-system (APS) component failures from failures unrelated to the APS. The negative class represents other recorded faults. Flagging an APS case triggers a workshop inspection. A false positive causes an unnecessary APS inspection, while a false negative misses a fault that may lead to a breakdown. The benchmark charges 500 cost units per missed APS fault and 10 per false alarm.

    [UCI APS Failure at Scania Trucks, DOI 10.24432/C51S51](https://doi.org/10.24432/C51S51)

    ## Executive summary
    """)
    code("""
    import json
    from pathlib import Path

    import pandas as pd
    from IPython.display import Image, Markdown, display

    artifacts = Path("artifacts")
    evidence = artifacts / "evidence"

    def read_json(path):
        return json.loads(path.read_text(encoding="utf-8"))

    audit = read_json(artifacts / "audit.json")
    development = read_json(artifacts / "development.json")
    verification = read_json(evidence / "verification.json")
    review = read_json(evidence / "stage-review.json")
    lock = read_json(artifacts / "final-lock.json")
    protocol = read_json(Path("workflow/protocol.json"))
    names = protocol["model_tie_order"]
    candidates = development["candidates"]
    selected = development["selected_model"]
    chosen = candidates[selected]["tuned"]
    majority_cost = candidates["all_negative"]["tuned"]["cost"]
    assert selected == verification["selected_model"] == lock["selected_model"]
    assert review["decision"] == verification["decision"] == "pass"

    reduction = 1 - chosen["cost"] / majority_cost
    display(Markdown(
        f"The selected development policy was **{selected.replace('_', ' ')}**. "
        f"It incurred **{chosen['cost']:,}** validation cost units, compared with "
        f"**{majority_cost:,}** for the majority-class baseline ({reduction:.1%} lower). "
        f"It detected **{chosen['tp']:,}** APS faults, missed **{chosen['fn']:,}**, "
        f"and produced **{chosen['fp']:,}** unnecessary inspections. "
        "These same validation outcomes were used to choose the operating policy. "
        "Independent official hold-out evaluation is pending."
    ))
    """)

    narrative("""
    ## Data provenance and split design

    The UCI CSV has a copyright preamble and an anonymized predictor schema. The audit verified the training SHA-256, parsed the lowercase `na` token as missing, and excluded the class column from model inputs. `pos` is encoded as 1. The split keeps identical predictor fingerprints together and retains each record, including any conflicting labels. The source cannot establish truck-level or temporal independence.

    An approximately 80/20 stratified partition separated model fitting from model and threshold selection. The split would keep repeated fingerprints together if found. Five inner folds use only the fitting partition. Each stage checks row coverage, disjoint indices and fingerprints, and class proportions.
    """)
    code("""
    training = audit["official_training"]
    print(f"Training SHA-256: {audit['provenance']['sha256']}")
    print(f"Split strategy: {audit['split']['strategy']}")
    display(pd.DataFrame([{
        "Official training rows": training["rows"],
        "Predictors": training["predictors"],
        "APS faults": training["class_counts"]["pos"],
        "Other faults": training["class_counts"]["neg"],
        "Missing cells": training["missing_cells"],
        "Records with missing values": training["records_with_missing"],
        "Duplicate groups": training["duplicate_predictor_groups"],
        "Rows in duplicate groups": training["rows_in_duplicate_predictor_groups"],
        "Conflicting groups": training["duplicate_groups_with_conflicting_labels"],
        "Rows dropped": training["rows_dropped"],
    }]).T.rename(columns={0: "Count"}))
    partitions = pd.DataFrame.from_dict(audit["split"]["outer"], orient="index")
    counts = partitions[["rows", "positive", "negative"]].astype(int).rename(columns={
        "rows": "Rows", "positive": "APS faults", "negative": "Other faults",
    })
    counts["APS share"] = partitions["positive_prevalence"].map(lambda value: f"{value:.2%}")
    display(counts)
    """)

    narrative("""
    ## Fitting-only exploratory analysis

    Start with the magnitude of the imbalance, then compare the features with the highest missingness and the distribution of missing predictors per record. Each class uses its own denominator in the two missingness plots. Missingness may carry information, so the development panel includes a missing-indicator ablation and native missing-value splits. Anonymized sensor definitions and collection metadata limit interpretation of the pattern.
    """)
    code("""
    missingness = pd.DataFrame.from_dict(audit["fit_partition_missingness"]["by_class"], orient="index")
    missingness["mean_missing_predictor_fraction"] = missingness["mean_missing_predictor_fraction"].map(
        lambda value: f"{value:.2%}"
    )
    display(missingness.rename(columns={
        "records": "Class records",
        "records_with_missing": "Records with missing values",
        "mean_missing_predictor_fraction": "Mean share of predictors missing",
        "median_missing_predictors": "Median missing predictors",
    }).round(4))
    display(Image(data=(artifacts / "eda.png").read_bytes()))
    """)

    narrative("""
    ## Models and selection protocol

    The preregistered panel contains two constant-decision baselines, two class-weighted logistic regressions, and two histogram gradient boosting variants. Logistic regression uses median imputation and standard scaling, with optional missingness indicators. Boosting handles missing values in the tree splits. Class weighting and threshold choice address imbalance. No resampling was used.

    Each model is a scikit-learn `Pipeline` fitted on the matching training IDs. The five-fold diagnostics use a fixed 0.50 threshold and show fold variation. The primary criterion was the smallest total cost on the fixed development validation partition after threshold tuning. Every distinct score and both constant decisions were considered. Ties favor fewer false negatives, then the higher threshold. Exact model-cost ties follow the preregistered candidate order.

    ## Cross-validation diagnostics on the fitting partition

    Average precision (AP) weights precision by successive increases in recall. ROC-AUC measures ranking over false-positive and true-positive rates. The standard deviations below describe fold-to-fold variation.
    """)
    code("""
    print(f"Preregistered criterion: {protocol['primary_selection']}")
    cv_rows = []
    for name in names:
        cv = candidates[name]["cv"]
        cv_rows.append({
            "Candidate": name,
            "Folds": len(cv["folds"]),
            "AP mean": cv["mean"]["average_precision"],
            "AP SD": cv["std"]["average_precision"],
            "ROC-AUC mean": cv["mean"]["roc_auc"],
            "ROC-AUC SD": cv["std"]["roc_auc"],
            "Cost/record mean": cv["mean"]["cost_per_record"],
            "Cost/record SD": cv["std"]["cost_per_record"],
        })
    display(pd.DataFrame(cv_rows).set_index("Candidate").round(4))
    """)

    narrative("""
    ## Development validation operating points

    The chosen operating points use the same labels that were used for model and threshold selection. Their costs and diagnostics describe selection performance. An independent estimate requires the reserved official test set.

    Accuracy is the fraction correct. Precision is the fraction of flags that identify APS faults. Recall is the fraction of APS faults caught. F1 is their harmonic mean. Precision and F1 are recorded as zero when the corresponding positive-class denominator is zero. Confusion counts use APS-related failure as the positive class.
    """)
    code("""
    rows = []
    for name in names:
        model = candidates[name]
        metrics = model["tuned"]
        rows.append({
            "Candidate": name, "Threshold": model["threshold"],
            "Cost at 0.50": model["default"]["cost"], "Chosen cost": metrics["cost"],
            "Cost per record": metrics["cost_per_record"],
            **{label: metrics[label.lower()] for label in ("TN", "FP", "FN", "TP")},
            "Accuracy": metrics["accuracy"], "Precision": metrics["precision"],
            "Recall": metrics["recall"], "F1": metrics["f1"],
            "ROC-AUC": metrics["roc_auc"], "AP": metrics["average_precision"],
        })
    comparison = pd.DataFrame(rows).set_index("Candidate")
    display(comparison.iloc[:, :8].round(4))
    display(comparison.iloc[:, 8:].round(4))
    display(Image(data=(artifacts / "development.png").read_bytes()))
    """)

    narrative("""
    ## Specialist execution and independent checks

    The coordinator assigned real Codex child tasks. Each specialist applied its own project skill and returned evidence. The data, modeling, and review Python entry points reported raw file opens. This is an in-process guard. Agent task instructions limited their scope to training, and the shared host filesystem was otherwise readable.

    Stage decisions are traceable to specialist-authored artifacts. The coordination record summarizes actual native assignments and replies. Raw per-child JSONL was unavailable in this managed session. The reporting specialist tested the presentation path on a synthetic fixture before building this notebook.
    """)
    code("""
    roles = {
        "data": ("Data quality, grouped splits, and EDA", "scania-data-audit"),
        "modeling": ("Pipeline fitting and threshold comparison", "scania-cost-modeling"),
        "review": ("Independent reconciliation of scopes, metrics, and selection", "scania-independent-review"),
        "reporting": ("Execution and saved rich-output checks", "scania-reporting"),
    }
    task_rows = []
    for role, (assignment, skill) in roles.items():
        rehearsal_path = f"rehearsal-{role}.json"
        rehearsal = read_json(evidence / rehearsal_path)
        gate = "Synthetic rich output verified"
        if role != "reporting":
            access = read_json(evidence / f"access-{role}.json")
            assert access["status"] == "passed"
            assert access["opened_read_only"] == ["aps_failure_training_set.csv"] and not access["denied"]
            gate = "Training CSV only in guarded command"
        task_rows.append({
            "Native task": f"/root/{role}", "Assignment": assignment, "Skill": skill,
            "Rehearsal record": rehearsal_path, "Rehearsal decision": rehearsal["decision"],
            "Observed gate": gate,
        })
    display(pd.DataFrame(task_rows).set_index("Native task"))
    print(f"Independent verification: {verification['decision']}")
    print(f"Synthetic verification tests passed: {review['synthetic_tests_passed']}")
    for finding in verification["findings"]:
        print(f"• {finding}")
    first_audit = read_json(evidence / "stage-data-attempt-1.json")
    rerun_audit = read_json(evidence / "stage-data.json")
    print(f"Actual parser correction: {first_audit['diagnosis']['correction']}")
    print(f"Training audit exit codes: {first_audit['exit_code']} → {rerun_audit['exit_code']}")
    print(f"Training audit checks passed after correction: {sum(rerun_audit['checks'].values())}")
    model_execution = read_json(evidence / "stage-modeling.json")
    warning_lines = sorted({
        line.strip() for line in model_execution["stderr"].splitlines() if "RuntimeWarning:" in line
    })
    if warning_lines:
        print("Modeling process runtime warnings:")
        for line in warning_lines:
            print(f"• {line.split('RuntimeWarning:', 1)[-1].strip()}")
    for name, records in verification.get("estimator_prediction_replay_warnings", {}).items():
        messages = sorted({record["message"] for record in records})
        if messages:
            print(f"Independent prediction replay warnings for {name}: {', '.join(messages)}")
    numerical = read_json(evidence / "model-logistic-numerical-check.json")["outputs"]
    for name, result in numerical.items():
        panel_status = "in locked panel" if name in lock["panel"] else "development ablation only"
        difference = result["maximum_absolute_probability_difference"]
        changed = result["threshold_decision_disagreements_using_raw_einsum_rounding"]
        print(f"Alternate scoring for {name} ({panel_status}): maximum score difference "
              f"{difference:.2e}, changed decisions {changed}.")
    correction = read_json(evidence / "data-split-correction.json")
    overlap = read_json(evidence / "rehearsal-review.json")["checks"]
    print(f"Synthetic grouped split correction: {correction['correction']}")
    print(f"Grouped split recheck exit code: {correction['recheck']['exit_code']}")
    print(f"Synthetic overlap check: {overlap[0]['stdout'].strip()} → {overlap[1]['stdout'].strip()}")
    """)

    narrative("""
    ## Final evaluation pending

    The development fit and its chosen threshold are frozen together. The official test split will be opened only after explicit approval and verification of the frozen configuration. One scoring run will apply the locked pipelines and thresholds, then report the same metrics and confusion counts for the prespecified panel. Model fitting and selection are complete for this lock.

    Transfer to another fleet or time period requires separate evidence. Missingness patterns can change, the feature names limit causal interpretation, and these benchmark records do not reconstruct a production triage timeline.
    """)
    code("""
    assert lock["state"] == "pending explicit user authorization"
    assert candidates[selected]["threshold"] == lock["selected_threshold"]
    display(pd.Series(lock["panel"], name="Frozen decision threshold").rename_axis("Final candidate").to_frame())
    print(f"Selected model: {selected}")
    print(f"Frozen threshold: {lock['selected_threshold']}")
    print(f"Threshold rule: {lock['threshold_rule']}")
    print(f"Official score status: {lock['state']}")
    print(f"Development model run: {development['resource_usage']['model_stage_wall_seconds']:.1f} s")
    peak_mib = development["resource_usage"]["model_stage_peak_rss_bytes"] / 2**20
    print(f"Development model process peak RSS: {peak_mib:.0f} MiB")
    """)

    narrative("""
    **Presentation pacing · about 14 minutes**

    2 minutes on the maintenance decision and summary, 3 on data and plots, 4 on models and cost, 3 on agent evidence and verification, and 2 on the frozen evaluation and limitations.
    """)

    return nbf.v4.new_notebook(
        cells=cells,
        metadata={
            "kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
            "language_info": {"name": "python", "file_extension": ".py", "mimetype": "text/x-python"},
        },
    )


def execute_notebook(notebook):
    config = Config({"HistoryManager": {"enabled": False}})
    shell = InteractiveShell.instance(config=config)
    number = 0
    for cell in notebook.cells:
        if cell.cell_type != "code":
            continue
        number += 1
        with capture_output() as captured:
            result = shell.run_cell(cell.source, store_history=True)
        if not result.success:
            raise RuntimeError(f"Notebook cell {number} failed\n{captured.stdout}\n{captured.stderr}") from (
                result.error_before_exec or result.error_in_exec
            )
        if result.execution_count != number:
            raise RuntimeError(f"Unexpected execution count in cell {number}")
        cell.execution_count = result.execution_count
        for name in ("stdout", "stderr"):
            stream = getattr(captured, name)
            if stream:
                cell.outputs.append(nbf.v4.new_output("stream", name=name, text=stream))
        for item in captured.outputs:
            cell.outputs.append(nbf.v4.new_output("display_data", data=item.data, metadata=item.metadata))


def verify_notebook(path):
    notebook = nbf.read(path, as_version=4)
    nbf.validate(notebook)
    cells = [cell for cell in notebook.cells if cell.cell_type == "code"]
    images, tables = [], 0
    for number, cell in enumerate(cells, 1):
        if (
            cell.source.splitlines()[0] != f"# [{number}]" or cell.execution_count != number or not cell.outputs
            or any(output.output_type == "error" for output in cell.outputs)
        ):
            raise ValueError(f"Numbering, execution, or saved output failed for code cell {number}")
        for output in cell.outputs:
            data = output.get("data", {})
            if "image/png" in data:
                image = b64decode(data["image/png"], validate=True)
                if not image.startswith(b"\x89PNG\r\n\x1a\n"):
                    raise ValueError("Invalid embedded PNG")
                images.append(hashlib.sha256(image).hexdigest())
            if "text/html" in data and "<table" in data["text/html"]:
                tables += 1
    expected = [hashlib.sha256((ARTIFACTS / name).read_bytes()).hexdigest()
                for name in ("eda.png", "development.png")]
    if images != expected or tables != 8:
        raise ValueError(f"Notebook lacks the expected embedded plots or tables: {len(images)} plots, {tables} tables")
    return {"code_cells": len(cells), "html_tables": tables, "embedded_png_sha256": images}


def main():
    start = time.perf_counter()
    os.chdir(ROOT)
    with tempfile.TemporaryDirectory(prefix="scania-notebook-") as temporary:
        os.environ["IPYTHONDIR"] = temporary
        work = Path(temporary) / NOTEBOOK.name
        notebook = make_notebook()
        execute_notebook(notebook)
        nbf.write(notebook, work)
        result = verify_notebook(work)
        with tempfile.NamedTemporaryFile(dir=NOTEBOOK.parent, prefix=".scania-notebook-", delete=False) as staged:
            staged_path = Path(staged.name)
            try:
                staged.write(work.read_bytes())
                staged.close()
                staged_path.replace(NOTEBOOK)
            finally:
                staged_path.unlink(missing_ok=True)
    result.update({
        "notebook_sha256": hashlib.sha256(NOTEBOOK.read_bytes()).hexdigest(),
        "wall_seconds": round(time.perf_counter() - start, 3),
    })
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
