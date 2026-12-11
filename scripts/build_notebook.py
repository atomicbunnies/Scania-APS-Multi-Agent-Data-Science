"""Build the presentation notebook from saved evidence and synthetic demonstrations."""

import hashlib
import importlib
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

    **CMPE 255 · Data Mining · Final verified results**

    The task is to distinguish air-pressure-system (APS) component failures from failures unrelated to the APS. The negative class represents other recorded faults. Flagging an APS case triggers a workshop inspection. A false positive causes an unnecessary APS inspection, while a false negative misses a fault that may lead to a breakdown. The benchmark charges 500 cost units per missed APS fault and 10 per false alarm.

    [UCI APS Failure at Scania Trucks, DOI 10.24432/C51S51](https://doi.org/10.24432/C51S51)

    ## Executive summary
    """)
    code("""
    import json
    from html import escape
    from inspect import getsource
    from io import BytesIO
    from pathlib import Path

    import numpy as np
    import pandas as pd
    from IPython.display import HTML, Image, Markdown, display
    from matplotlib.figure import Figure

    artifacts = Path("artifacts")
    evidence = artifacts / "evidence"

    def read_json(path):
        return json.loads(path.read_text(encoding="utf-8"))

    def show_source(function, start=None, stop=None):
        source = getsource(function)
        left = source.index(start) if start else 0
        right = source.index(stop, left) if stop else len(source)
        snippet = escape(source[left:right].rstrip())
        display(HTML(
            '<pre aria-label="Python source excerpt" style="margin:0.5em 0; padding:14px; '
            'overflow-x:auto; white-space:pre; tab-size:4; border:1px solid #64748b; '
            'border-radius:6px; background-color:#111827; color:#f8fafc; '
            'font-family:ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace; '
            'font-size:13px; line-height:1.5;"><code style="background:transparent; '
            f'color:#f8fafc; font:inherit;">{snippet}</code></pre>'
        ))

    def show_figure(figure):
        with BytesIO() as buffer:
            figure.savefig(buffer, format="png", dpi=135, bbox_inches="tight", facecolor="white")
            display(Image(data=buffer.getvalue()))

    audit = read_json(artifacts / "audit.json")
    development = read_json(artifacts / "development.json")
    verification = read_json(evidence / "verification.json")
    official_verification = read_json(evidence / "official-verification.json")
    review = read_json(evidence / "stage-review.json")
    lock = read_json(artifacts / "final-lock.json")
    official = read_json(artifacts / "official-holdout.json")
    protocol = read_json(Path("workflow/protocol.json"))
    names = protocol["model_tie_order"]
    candidates = development["candidates"]
    selected = development["selected_model"]
    chosen = candidates[selected]["tuned"]
    majority_cost = candidates["all_negative"]["tuned"]["cost"]
    assert selected == verification["selected_model"] == lock["selected_model"]
    assert review["decision"] == verification["decision"] == "pass"
    assert official_verification["decision"] == "pass"
    assert official["selected_model"] == selected
    assert official["lock_sha256"] == official_verification["lock_sha256"]

    reduction = 1 - chosen["cost"] / majority_cost
    official_chosen = official["panel"][selected]
    official_baseline = official["panel"]["all_negative"]
    official_reduction = 1 - official_chosen["cost"] / official_baseline["cost"]
    display(Markdown(
        f"The selected development policy was **{selected.replace('_', ' ')}**. "
        f"It incurred **{chosen['cost']:,}** validation cost units, compared with "
        f"**{majority_cost:,}** for the majority-class baseline ({reduction:.1%} lower). "
        f"It detected **{chosen['tp']:,}** APS faults, missed **{chosen['fn']:,}**, "
        f"and produced **{chosen['fp']:,}** unnecessary inspections. "
        "These same validation outcomes were used to choose the operating policy. "
        f"On the untouched **16,000-row official hold-out**, the frozen policy detected "
        f"**{official_chosen['tp']:,} of {official_chosen['positives']:,}** APS faults, missed "
        f"**{official_chosen['fn']:,}**, and produced **{official_chosen['fp']:,}** false alarms. "
        f"Its official cost was **{official_chosen['cost']:,}**, which is "
        f"**{official_reduction:.1%} lower** than the all-negative baseline."
    ))
    """)

    narrative("""
    ## Specialist agents and review gates

    This notebook reads aggregate evidence from the completed development run. It displays excerpts from the project and runs small synthetic demonstrations. The agent handoffs and fitted-model results below come from the original execution records.
    """)
    code("""
    figure = Figure(figsize=(11, 2.2))
    ax = figure.add_subplot()
    ax.set_axis_off()
    stages = [("Data audit", "Input and split gate"),
              ("Modeling", "Fit and cost checks"),
              ("Independent review", "Reconcile and approve"),
              ("Reporting", "Verify saved outputs")]
    ax.text(.5, .91, "Codex coordinator assigns work and routes corrections",
            ha="center", transform=ax.transAxes, weight="bold", color="#123047")
    for i, (role, gate) in enumerate(stages):
        x = .125 + .25 * i
        ax.text(x, .52, role, transform=ax.transAxes, ha="center", va="center",
                color="white", weight="bold", bbox={"boxstyle": "round,pad=.40", "fc": "#23678c", "ec": "none"})
        ax.text(x, .25, gate, transform=ax.transAxes, ha="center", color="#123047")
        if i < len(stages) - 1:
            ax.annotate("", xy=(x + .145, .52), xytext=(x + .106, .52),
                        xycoords="axes fraction", arrowprops={"arrowstyle": "->", "color": "#23678c"})
    ax.text(.5, .03, "Failed checks return to the responsible specialist for a documented recheck",
            ha="center", transform=ax.transAxes, color="#485a6b")
    show_figure(figure)
    """)

    code(r"""
    roles = {
        "data": ("scania-data-audit", "Verified input, audit, and splits"),
        "modeling": ("scania-cost-modeling", "Fitted candidates and threshold comparison"),
        "review": ("scania-independent-review", "Independent reconciliation and verdict"),
        "reporting": ("scania-reporting", "Executed Phase 2 notebook and rich-output checks"),
    }
    for role, (skill, handoff) in roles.items():
        body = (Path("skills") / skill / "SKILL.md").read_text().split("---", 2)[2].strip()
        instruction = body.split(". ", 1)[0].rstrip(".") + "."
        filename = f"stage-{role}.json"
        record = read_json(evidence / filename)
        exits = ([command["exit_code"] for command in record["commands"]]
                 if role == "review" else [record["exit_code"]])
        assert exits and all(exit_code == 0 for exit_code in exits)
        display(Markdown(f"**{role.title()} · `{skill}`**  "
                         f"\n> {instruction}\n\nRecorded handoff · {handoff}. "
                         f"Successful command exits: {exits}. Record: `{filename}`."))
    """)

    narrative("""
    ## Training data provenance and parsing

    The cell displays the real loader and runs the parser on two invented records with the project schema. The published audit below gives the actual training-data inspection results.
    """)
    code(r"""
    from src.data import load_training, parse_aps_csv

    show_source(load_training, stop="    if labels.value_counts")
    show_source(parse_aps_csv, start="                    if token == ", stop="                features[rows")
    header = ["class", *audit["features"]]
    examples = [header, ["neg", "na", *(["0"] * (len(header) - 2))],
                ["pos", "4", *(["0"] * (len(header) - 2))]]
    fixture = "\n" * audit["provenance"]["preamble_lines"] + "\n".join(",".join(row) for row in examples)
    synthetic_x, synthetic_y, _ = parse_aps_csv(fixture.encode("ascii"), expected_rows=2)
    assert synthetic_y.tolist() == [0, 1] and "class" not in synthetic_x
    assert pd.isna(synthetic_x.iat[0, 0]) and synthetic_x.iat[1, 0] == 4
    print("Executed synthetic parser: labels [0, 1], lowercase na → missing, target kept out of predictors.")
    """)

    narrative("""
    ## Training data quality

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
    ## Stratification and row identity

    Stratification keeps the rare APS class represented in every partition. The project builds the outer validation split first and creates all five CV folds inside the fitting partition. Row IDs remain attached to each record. An identical predictor fingerprint would keep duplicate records together.
    """)
    code("""
    from src.data import make_splits

    show_source(make_splits, start="        fit = rows[fitting]", stop="        except ValueError")
    demo_labels = np.tile([0, 0, 0, 1, 1], 50)
    demo_splits, demo_split = make_splits(demo_labels, np.arange(len(demo_labels)), protocol)
    assert not np.intersect1d(demo_splits["fit"], demo_splits["validation"]).size
    print("Synthetic demonstration:", demo_split["strategy"],
          "| fit", len(demo_splits["fit"]), "| validation", len(demo_splits["validation"]))
    print("Recorded development split:", audit["split"]["strategy"],
          "| positives per partition:", counts["APS faults"].to_dict())
    """)

    narrative("""
    ## Models and selection protocol

    The preregistered panel contains two constant-decision baselines, two class-weighted logistic regressions, and two histogram gradient boosting variants. Logistic regression uses median imputation and standard scaling, with optional missingness indicators. Boosting handles missing values in the tree splits. Class weighting and threshold choice address imbalance. No resampling was used.

    Each model is a scikit-learn `Pipeline` fitted on the matching training IDs. The five-fold diagnostics use a fixed 0.50 threshold and show fold variation. The primary criterion was the smallest total cost on the fixed development validation partition after threshold tuning. Every distinct score and both constant decisions were considered. Ties favor fewer false negatives, then the higher threshold. Exact model-cost ties follow the preregistered candidate order.

    """)

    code("""
    from src.modeling import make_pipeline

    show_source(make_pipeline)
    for name in ("all_negative", "logistic_balanced", "hist_balanced"):
        pipeline = make_pipeline(name, protocol["candidates"][name], [0], ["demo_sensor"], protocol["seed"])
        print(name, "→", " → ".join(type(step).__name__ for _, step in pipeline.steps))
    print("Constructed unfitted examples from the recorded settings.")
    """)

    code("""
    from src.modeling import _fit_score

    show_source(_fit_score, stop="    return pipeline")
    assert all(
        candidate["fit_scope"]["fit_rows"] == development["fit_rows"]
        and candidate["fit_scope"]["validation_rows"] == development["validation_rows"]
        for candidate in candidates.values()
    )
    print("Recorded outer fit scope verified for all six candidates.")
    """)

    narrative("""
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
    ## Choosing a cost-sensitive threshold

    Lowering the threshold can catch more APS faults at the cost of extra inspections. A missed fault costs 50 times as much as an unnecessary inspection. The sweep examines all distinct scores and both constant decisions. It favors fewer missed faults, then the higher threshold, on a cost tie.
    """)
    code("""
    from src.modeling import _fit_candidates, select_threshold

    show_source(_fit_candidates, start="        for number,", stop="        tuned =")
    show_source(select_threshold)
    demo_threshold = select_threshold([0, 0, 1, 1], [0.10, 0.65, 0.60, 0.80])
    assert demo_threshold == {"threshold": 0.6, "fp": 1, "fn": 0, "tp": 2, "cost": 10}
    print("Executed synthetic sweep:", demo_threshold)
    print("Recorded development threshold:", candidates[selected]["threshold"],
          "| validation cost:", chosen["cost"])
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
    figure = Figure(figsize=(8, 3.0), layout="constrained")
    ax = figure.add_subplot()
    index = np.arange(len(comparison))
    ax.barh(index - .18, comparison["Cost at 0.50"], .32, color="#aebdca", label="Fixed 0.50")
    ax.barh(index + .18, comparison["Chosen cost"], .32, color="#167d82", label="Chosen policy")
    ax.set(yticks=index, yticklabels=[name.replace("_", " ") for name in names],
           xlabel="Cost units", title="Development validation cost by candidate")
    ax.invert_yaxis()
    ax.legend(frameon=False)
    show_figure(figure)
    """)

    code("""
    matrix = [[chosen["tn"], chosen["fp"]], [chosen["fn"], chosen["tp"]]]
    assert sum(map(sum, matrix)) == development["validation_rows"]
    assert 10 * matrix[0][1] + 500 * matrix[1][0] == chosen["cost"]
    figure = Figure(figsize=(5.2, 3.6), layout="constrained")
    ax = figure.add_subplot()
    ax.imshow([[0, 1], [1, 0]], cmap="Blues", vmin=-.3, vmax=2.7)
    for row in range(2):
        for col in range(2):
            ax.text(col, row, f"{matrix[row][col]:,}", ha="center", va="center",
                    color="#123047", fontsize=16, weight="bold")
    ax.set(xticks=[0, 1], xticklabels=["Other fault", "APS fault"],
           yticks=[0, 1], yticklabels=["Other fault", "APS fault"],
           xlabel="Predicted", ylabel="Actual", title="Selected policy · development validation")
    show_figure(figure)
    print("The darker cells mark errors. Each cell shows a record count.")
    """)

    narrative("""
    ## Specialist execution and independent checks

    The coordinator assigned real Codex child tasks. Each specialist applied its own project skill and returned evidence. The data, modeling, and review Python entry points reported raw file opens. This is an in-process guard. Agent task instructions limited their scope to training, and the shared host filesystem was otherwise readable.

    Stage decisions are traceable to specialist-authored artifacts. The coordination record summarizes actual native assignments and replies. Raw per-child JSONL was unavailable in this managed session. The reporting specialist tested the presentation path on a synthetic fixture before building this notebook.
    """)
    code("""
    for role in ("data", "modeling", "review"):
        access = read_json(evidence / f"access-{role}.json")
        assert access["status"] == "passed" and not access["denied"]
        assert access["opened_read_only"] == ["aps_failure_training_set.csv"]
    assert verification["fit_and_validation_coverage"] == training["rows"]
    assert verification["cv_metrics_reconciled_to_saved_scores"]
    assert all(audit["split"]["checks"].values())
    reported_costs = {name: candidate["tuned"]["cost"] for name, candidate in candidates.items()}
    assert set(names) == set(reported_costs) == set(protocol["candidates"])
    assert verification["verified_cost"] == reported_costs
    assert verification["selected_threshold"] == lock["selected_threshold"] == candidates[selected]["threshold"]
    for candidate in candidates.values():
        result = candidate["tuned"]
        assert result["cost"] == 10 * result["fp"] + 500 * result["fn"]
    fold_count = len(names) * verification["cv_folds_verified"]
    display(pd.DataFrame([
        ("Guarded data opens", "Training CSV only in three stages", "Keep official test data out of development"),
        ("Split coverage and overlap", f"{training['rows']:,} rows, disjoint IDs and fingerprints", "Prevent row or duplicate reuse across partitions"),
        ("Class proportions", "1.67% APS in both outer partitions", "Keep rare faults represented"),
        ("Pipeline scope and target", "Fit-scope hashes and predictor schema verified", "Keep validation rows and the label out of fitting inputs"),
        ("Resampling", "Original fitting rows and approved pipeline steps verified", "Use class weights without duplicating or moving records"),
        ("Threshold selection", "Validation minima reproduced, winning threshold matches lock", "Reserve independent assessment for the official hold-out"),
        ("Metric reconciliation", f"{fold_count} candidate-fold score sets reconciled", "Tie confusion counts and cost to saved predictions"),
        ("Candidate coverage", f"All {len(names)} preregistered policies reported and reconciled", "Expose poor results as well as the winner"),
        ("Controlled test suite", f"{review['synthetic_tests_passed']} tests passed", "Exercise failure detection on synthetic inputs"),
    ], columns=["Check", "Observed result", "Why it matters"]))
    print(f"Independent decision: {verification['decision']}")
    first_audit = read_json(evidence / "stage-data-attempt-1.json")
    rerun_audit = read_json(evidence / "stage-data.json")
    correction = read_json(evidence / "data-split-correction.json")
    overlap = read_json(evidence / "rehearsal-review.json")["checks"]
    assert first_audit["exit_code"] != 0 and rerun_audit["exit_code"] == 0
    assert correction["previous_attempts"][0]["exit_code"] != 0 and correction["recheck"]["exit_code"] == 0
    assert [attempt["exit_code"] for attempt in overlap] == [1, 0]
    display(pd.DataFrame([
        ("Training parser", "Rejected valid short names am_0 and ec_00",
         f"Kept source names and schema checks. {sum(rerun_audit['checks'].values())} audit checks passed."),
        ("Synthetic grouped split", "Shuffling missed the class tolerance",
         "Seeded group relabeling preserved group counts. The synthetic recheck passed."),
        ("Synthetic overlap", overlap[0]["stdout"].strip(), overlap[1]["stdout"].strip()),
    ], columns=["Evidence", "Initial result", "Correction or recheck"]))

    numerical = read_json(evidence / "model-logistic-numerical-check.json")["outputs"]
    print("Numerical review: alternate arithmetic checked the logistic matrix-multiplication warnings.")
    for name, result in numerical.items():
        panel_status = "in locked panel" if name in lock["panel"] else "development ablation only"
        difference = result["maximum_absolute_probability_difference"]
        changed = result["threshold_decision_disagreements_using_raw_einsum_rounding"]
        print(f"Alternate scoring for {name} ({panel_status}): maximum score difference "
              f"{difference:.2e}, changed decisions {changed}.")
    official_numerical = official_verification["warnings"]["logistic_numerical_check"]["logistic_balanced"]
    print("Official logistic warning check: maximum alternate-arithmetic score difference "
          f"{official_numerical['maximum_absolute_probability_difference']:.2e}, "
          f"changed decisions {official_numerical['threshold_decision_disagreements']}, "
          f"cost {official_numerical['alternate_arithmetic_cost']:,}.")
    """)

    narrative("""
    ## Official hold-out results

    After explicit authorization, the evaluator verified all 19 pinned inputs and the original fitted model snapshot. It then applied the four locked policies once to the official hold-out. The selected model and threshold were not changed. The independent verifier reconstructed every metric and cost from a separate prediction replay.

    The histogram model has lower official cost than every prespecified comparison. Its accuracy is slightly below the all-negative baseline because accuracy rewards the dominant class, but it catches 362 of 375 APS faults. Cost, recall, and precision explain the practical tradeoff more clearly.
    """)
    code("""
    assert candidates[selected]["threshold"] == lock["selected_threshold"]
    assert official_verification["selected_threshold"] == lock["selected_threshold"] == 0.08521845204385863
    assert official_verification["panel_metrics_verified"] == official["panel"]
    final_rows = []
    for name, threshold in lock["panel"].items():
        metrics = official["panel"][name]
        final_rows.append({
            "Policy": name, "Frozen threshold": threshold,
            "TN": metrics["tn"], "FP": metrics["fp"], "FN": metrics["fn"], "TP": metrics["tp"],
            "Accuracy": metrics["accuracy"], "Precision": metrics["precision"],
            "Recall": metrics["recall"], "F1": metrics["f1"],
            "ROC-AUC": metrics["roc_auc"], "AP": metrics["average_precision"],
            "Cost": metrics["cost"], "Cost/record": metrics["cost_per_record"],
        })
    final_comparison = pd.DataFrame(final_rows).set_index("Policy")
    display(final_comparison.round(4))

    development_selected = development["candidates"][selected]["tuned"]
    dev_test = pd.DataFrame([
        {"Split": "Development validation", **development_selected},
        {"Split": "Official hold-out", **official_chosen},
    ]).set_index("Split")
    display(dev_test[["n", "positives", "tn", "fp", "fn", "tp", "accuracy", "precision",
                      "recall", "f1", "roc_auc", "average_precision", "cost", "cost_per_record"]].round(4))

    figure = Figure(figsize=(10.5, 3.7), layout="constrained")
    cost_ax, matrix_ax = figure.subplots(1, 2, width_ratios=[1.15, 1])
    costs = final_comparison["Cost"]
    positions = np.arange(len(costs))
    cost_ax.barh(positions, costs, color=["#167d82", "#aebdca", "#aebdca", "#23678c"])
    cost_ax.set(yticks=positions, yticklabels=[name.replace("_", " ") for name in costs.index],
                xlabel="Cost units", title="Official hold-out cost")
    cost_ax.invert_yaxis()
    cost_ax.grid(alpha=.25, axis="x")
    final_matrix = [[official_chosen["tn"], official_chosen["fp"]],
                    [official_chosen["fn"], official_chosen["tp"]]]
    matrix_ax.imshow([[0, 1], [1, 0]], cmap="Blues", vmin=-.3, vmax=2.7)
    for row in range(2):
        for col in range(2):
            matrix_ax.text(col, row, f"{final_matrix[row][col]:,}", ha="center", va="center",
                           color="#123047", fontsize=15, weight="bold")
    matrix_ax.set(xticks=[0, 1], xticklabels=["Other fault", "APS fault"],
                  yticks=[0, 1], yticklabels=["Other fault", "APS fault"],
                  xlabel="Predicted", ylabel="Actual", title="Selected official confusion matrix")
    show_figure(figure)

    checks = official_verification["checks"]
    display(pd.Series(checks, name="Passed").rename_axis("Independent final check").to_frame())
    logistic_check = official_verification["warnings"]["logistic_numerical_check"]["logistic_balanced"]
    display(pd.DataFrame([{
        "Benchmark": "logistic_balanced",
        "Observed prediction warnings": len(official_verification["warnings"]["prediction_replay"]["logistic_balanced"]),
        "Maximum probability difference": logistic_check["maximum_absolute_probability_difference"],
        "Changed threshold decisions": logistic_check["threshold_decision_disagreements"],
        "Reported cost": logistic_check["reported_cost"],
        "Alternate-arithmetic cost": logistic_check["alternate_arithmetic_cost"],
    }]).set_index("Benchmark"))
    print(f"Frozen selected policy: {selected} at threshold {lock['selected_threshold']}")
    print(f"Official cost reduction versus all-negative: {official_reduction:.2%}")
    print("No model fitting, threshold search, or post-hold-out selection occurred.")
    """)

    narrative("""
    ## Conclusion and limitations

    The frozen histogram policy generalized well to the official hold-out: recall increased from 96.0% to 96.5%, precision increased from 37.8% to 45.5%, and cost per record increased modestly from 0.597 to 0.678. The total official cost was 10,840, compared with 187,500 for predicting every case as non-APS.

    The predictors are anonymized, so the result cannot explain which physical sensors cause a fault. The benchmark does not establish truck-level or time-based independence, and results may change for another fleet, period, missingness pattern, or cost policy. The logistic benchmark emitted numerical matrix-multiplication warnings. Alternate arithmetic changed its probabilities by at most about `6.22 × 10⁻¹⁵`, changed no decisions, and reproduced the same cost; the underlying host-specific warning cause remains unresolved.

    **Presentation pacing · about 15 minutes.** Spend 3 minutes on the problem and agents, 4 on data and leakage controls, 5 on development and final results, and 3 on verification and limitations.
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
    images, tables, source_panels = [], 0, 0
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
            if "text/html" in data and 'aria-label="Python source excerpt"' in data["text/html"]:
                source_panels += 1
                html = data["text/html"]
                if (
                    "background-color:#111827" not in html
                    or "color:#f8fafc" not in html
                    or ".output_html" in html
                ):
                    raise ValueError("Source excerpt is missing theme-independent contrast")
    eda = hashlib.sha256((ARTIFACTS / "eda.png").read_bytes()).hexdigest()
    if len(cells) != 15 or len(images) != 5 or images[1] != eda or tables != 12 or source_panels != 7:
        raise ValueError(
            f"Unexpected notebook coverage: {len(cells)} code cells, {len(images)} plots, "
            f"{tables} tables, {source_panels} source panels"
        )
    return {
        "code_cells": len(cells), "html_tables": tables,
        "source_code_panels": source_panels, "embedded_png_sha256": images,
    }


def main():
    start = time.perf_counter()
    os.chdir(ROOT)
    with tempfile.TemporaryDirectory(prefix="scania-notebook-") as temporary:
        os.environ["IPYTHONDIR"] = temporary
        os.environ["MPLCONFIGDIR"] = temporary
        os.environ["XDG_CACHE_HOME"] = temporary
        # Initialize Matplotlib before collecting notebook cell output.
        importlib.import_module("matplotlib.figure")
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
