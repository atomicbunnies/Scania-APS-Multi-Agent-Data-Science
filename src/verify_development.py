"""Reconcile the Scania development artifacts independently, before hold-out release."""

import hashlib
import math
import warnings

import joblib
import numpy as np
from scipy.special import expit
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, average_precision_score, confusion_matrix, f1_score,
    precision_score, recall_score, roc_auc_score, roc_curve,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from src.common import ARTIFACTS, PRIVATE, PROTOCOL_PATH, ROOT, read_json, sha256, write_json
from src.fit_scope import FitScope


METRIC_FIELDS = ("accuracy", "precision", "recall", "f1", "roc_auc",
                 "average_precision", "cost", "cost_per_record")
BASELINES = {"all_negative": 0, "all_positive": 1}
EXPECTED_CANDIDATES = {
    *BASELINES, "logistic_balanced", "logistic_indicators", "hist_unweighted", "hist_balanced",
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def same(actual, expected, context):
    """Compare reported values recursively, with explicit tolerance for floating point."""
    if isinstance(expected, dict):
        require(isinstance(actual, dict) and actual.keys() == expected.keys(), f"{context}: fields")
        for key, value in expected.items():
            same(actual[key], value, f"{context}.{key}")
    elif isinstance(expected, (float, np.floating)):
        require(isinstance(actual, (int, float, np.number))
                and math.isclose(actual, expected, rel_tol=1e-10, abs_tol=1e-12),
                f"{context}: observed {actual!r}, expected {expected!r}")
    else:
        require(actual == expected, f"{context}: observed {actual!r}, expected {expected!r}")


def assert_features(features, labels, approved_columns):
    require("class" not in features.columns and not features.columns.has_duplicates,
            "the target column or a duplicate column is present in predictors")
    require(list(features.columns) == approved_columns and features.shape[1] == 170,
            "feature names are inconsistent with the training data contract")
    require(features.index.is_unique and features.index.equals(labels.index),
            "feature and label row IDs are not aligned")
    require(set(labels.unique()) == {0, 1}, "unexpected binary target mapping")


def verify_partition(labels, fit, validation, parent, group_ids, tolerance):
    """Check independent set membership, coverage, group isolation and exact support."""
    for indices in (fit, validation, parent):
        require(indices.ndim == 1 and np.issubdtype(indices.dtype, np.integer)
                and len(indices) and np.all((indices >= 0) & (indices < len(labels))),
                "malformed partition row IDs")
        require(len(set(indices)) == len(indices), "a partition repeats a row ID")
    fit_set, validation_set, parent_set = set(fit), set(validation), set(parent)
    require(fit_set.isdisjoint(validation_set), "fit and validation rows overlap")
    require(fit_set | validation_set == parent_set, "partition loses rows or includes out-of-scope rows")
    require(set(group_ids[fit]).isdisjoint(group_ids[validation]),
            "equivalent predictor groups overlap")
    parent_prevalence = float(np.count_nonzero(labels[parent]) / len(parent))
    result = {}
    for part, indices in (("fit", fit), ("validation", validation)):
        positives = int(np.count_nonzero(labels[indices]))
        prevalence = positives / len(indices)
        delta = abs(prevalence - parent_prevalence)
        require(0 < positives < len(indices) and delta <= tolerance,
                f"{part} class support or prevalence exceeds the protocol tolerance")
        result[part] = {"rows": len(indices), "positive": positives,
                        "negative": len(indices) - positives, "positive_prevalence": prevalence,
                        "delta_from_parent": delta}
    return result


def independent_groups(features, labels):
    """Identify duplicate rows using pandas equality, then group exact numeric rows."""
    duplicate_rows = np.flatnonzero(features.duplicated(keep=False))
    groups = np.arange(len(features))
    representatives = {}
    labels_per_group = {}
    for index, row in zip(duplicate_rows, features.iloc[duplicate_rows].to_numpy(), strict=True):
        # Canonicalize signed zero and all NaN representations before exact byte equality.
        key = np.where(row == 0, 0.0, np.where(np.isnan(row), np.nan, row)).tobytes()
        group = representatives.setdefault(key, index)
        groups[index] = group
        labels_per_group.setdefault(group, set()).add(labels[index])
    require(len(duplicate_rows) >= 2 * len(representatives), "singleton duplicate group")
    return groups, len(representatives), len(duplicate_rows), sum(
        len(classes) > 1 for classes in labels_per_group.values()
    )


def verify_audit(features, labels, label_array, provenance, audit, split_file, protocol):
    assert_features(features, labels, audit["features"])
    same(audit["provenance"], provenance, "training provenance")
    groups, repeated, duplicates, conflicts = independent_groups(features, label_array)
    missing = np.isnan(features.to_numpy())
    audit_counts = {
        "rows": len(features), "predictors": features.shape[1],
        "class_counts": {"neg": int(np.count_nonzero(label_array == 0)),
                         "pos": int(np.count_nonzero(label_array == 1))},
        "missing_cells": int(np.count_nonzero(missing)),
        "predictors_with_missing": int(np.count_nonzero(missing.any(axis=0))),
        "records_with_missing": int(np.count_nonzero(missing.any(axis=1))),
        "entirely_missing_predictors": int(np.count_nonzero(missing.all(axis=0))),
        "duplicate_predictor_groups": repeated, "rows_in_duplicate_predictor_groups": duplicates,
        "duplicate_groups_with_conflicting_labels": conflicts, "rows_dropped": 0,
    }
    same(audit["official_training"], audit_counts, "data audit counts")
    tolerance = protocol["maximum_absolute_positive_prevalence_delta"]
    require(audit["split"]["manifest_sha256"] == sha256(split_file), "split manifest digest mismatch")
    require(audit["split"]["strategy"] == ("StratifiedGroupKFold" if duplicates else "StratifiedKFold"),
            "split strategy is incompatible with duplicate groups")
    expected_keys = {"fit", "validation"}
    for fold in range(protocol["cv_folds"]):
        expected_keys.update((f"cv{fold}_fit", f"cv{fold}_validation"))
    with np.load(split_file, allow_pickle=False) as stored:
        require(set(stored.files) == expected_keys, "unexpected split manifest entries")
        fit, validation = stored["fit"], stored["validation"]
        folds = [(stored[f"cv{fold}_fit"], stored[f"cv{fold}_validation"])
                 for fold in range(protocol["cv_folds"])]
    outer = verify_partition(label_array, fit, validation, np.arange(len(labels)), groups, tolerance)
    same(audit["split"]["outer"], outer, "outer split")
    require(len(audit["split"]["inner"]) == len(folds), "unexpected CV audit count")
    for number, ((fold_fit, fold_validation), report) in enumerate(
        zip(folds, audit["split"]["inner"], strict=True)
    ):
        fold = verify_partition(label_array, fold_fit, fold_validation, fit, groups, tolerance)
        same(report, fold, f"CV split {number}")
    require(np.array_equal(np.sort(np.concatenate([test for _, test in folds])), np.sort(fit)),
            "CV evaluation folds do not cover fitting rows exactly once")
    return fit, validation, folds, outer


def reconstruct_metrics(y, scores, threshold):
    require(y.ndim == 1 and scores.shape == y.shape and set(np.unique(y)) == {0, 1},
            "predictions do not match binary labels")
    require(np.isfinite(scores).all() and np.all((scores >= 0) & (scores <= 1)),
            "invalid probability scores")
    if isinstance(threshold, str):
        require(threshold in BASELINES, "unknown constant endpoint")
        decisions = np.full(y.shape, BASELINES[threshold], dtype=np.int8)
    else:
        require(isinstance(threshold, (int, float)) and 0 <= threshold <= 1,
                "invalid decision threshold")
        decisions = scores >= threshold
    tn, fp, fn, tp = (int(count) for count in confusion_matrix(y, decisions, labels=[0, 1]).ravel())
    row_costs = np.where(y == decisions, 0, np.where(y == 0, 10, 500))
    cost = int(row_costs.sum())
    return {"n": len(y), "positives": int(np.count_nonzero(y)),
            "tn": tn, "fp": fp, "fn": fn, "tp": tp,
            "accuracy": float(accuracy_score(y, decisions)),
            "precision": float(precision_score(y, decisions, zero_division=0)),
            "recall": float(recall_score(y, decisions, zero_division=0)),
            "f1": float(f1_score(y, decisions, zero_division=0)),
            "roc_auc": float(roc_auc_score(y, scores)),
            "average_precision": float(average_precision_score(y, scores)), "cost": cost,
            "cost_per_record": cost / len(y)}


def independent_threshold(y, scores):
    """Recover confusion values from every ROC boundary, including both endpoints."""
    positives = int(np.count_nonzero(y))
    negatives = len(y) - positives
    fpr, tpr, values = roc_curve(y, scores, drop_intermediate=False)
    fp_entries = np.rint(fpr[1:] * negatives).astype(int)
    tp_entries = np.rint(tpr[1:] * positives).astype(int)
    options = [("all_negative", math.inf, 0, 0), ("all_positive", -math.inf, negatives, positives)]
    options.extend((float(value), float(value), int(fp), int(tp))
                   for value, fp, tp in zip(values[1:], fp_entries, tp_entries, strict=True))
    threshold, _, fp, tp = min(options, key=lambda point: (
        10 * point[2] + 500 * (positives - point[3]), positives - point[3], -point[1]))
    fn = positives - tp
    return {"threshold": threshold, "fp": fp, "fn": fn, "tp": tp, "cost": 10 * fp + 500 * fn}


def verify_candidate_metrics(name, report, y, scores):
    optimum = independent_threshold(y, scores)
    same(report["sweep"], {"boundaries": int(np.unique(scores).size) + 2,
                           "minimum_unrestricted": optimum}, f"{name} sweep")
    threshold = name if name in BASELINES else optimum["threshold"]
    same(report["threshold"], threshold, f"{name} threshold")
    same(report["tuned"], reconstruct_metrics(y, scores, threshold), f"{name} tuned")
    same(report["default"], reconstruct_metrics(y, scores, 0.5), f"{name} default")
    return report["tuned"]["cost"]


def digest_ids(index):
    return hashlib.sha256(np.array(index, dtype="<i8").tobytes()).hexdigest()


def verify_scope(scope, fit, validation, context):
    warnings = scope.get("warnings")
    require(isinstance(warnings, list) and all(isinstance(item, str) for item in warnings),
            f"{context}: malformed estimator warnings")
    same(scope, {"fit_rows": len(fit), "fit_ids_sha256": digest_ids(fit),
                 "validation_rows": len(validation), "validation_ids_sha256": digest_ids(validation),
                 "warnings": warnings}, context)
    return warnings


def verify_cv(report, label_array, folds, scores_archive, name):
    same(report["threshold"], 0.5, f"{name} CV threshold")
    require(len(report["folds"]) == len(folds), f"{name}: missing CV folds")
    warnings = []
    for i, ((fit, validation), record) in enumerate(zip(folds, report["folds"], strict=True)):
        context = f"{name} CV fold {i}"
        same(record["fold"], i, f"{context} fold index")
        warnings.extend(verify_scope(record["fit_scope"], fit, validation, context))
        labels = label_array[validation]
        expected = reconstruct_metrics(labels, scores_archive[f"cv{i}_{name}"], 0.5)
        same(record["metrics"], expected, f"{context} metrics")
    aggregate = {key: [fold["metrics"][key] for fold in report["folds"]] for key in METRIC_FIELDS}
    same(report["mean"], {key: float(np.mean(values)) for key, values in aggregate.items()},
         f"{name} CV means")
    same(report["std"], {key: float(np.std(values, ddof=1)) for key, values in aggregate.items()},
         f"{name} CV standard deviations")
    return warnings


def verify_winner(reported, costs, tie_order):
    require(set(costs) == set(tie_order) and len(costs) == len(tie_order), "incomplete candidate panel")
    best_cost = min(costs.values())
    best = next(name for name in tie_order if costs[name] == best_cost)
    same(reported, best, "minimum-cost candidate")
    return best


def verify_saved_pipeline(name, model, settings, features, fit, validation, expected_scores):
    require(isinstance(model, Pipeline), f"{name}: expected a fitted sklearn Pipeline")
    logistic = name.startswith("logistic_")
    expected_steps = ["fit_scope", "imputer", "scaler", "classifier"] if logistic else [
        "fit_scope", "classifier"]
    same(list(model.named_steps), expected_steps, f"{name} pipeline step order")
    scope, classifier = model.named_steps["fit_scope"], model.named_steps["classifier"]
    require(isinstance(scope, FitScope) and tuple(scope.allowed_ids) == tuple(fit)
            and scope.fit_count_ == len(fit) and scope.fit_ids_sha256_ == digest_ids(fit)
            and list(scope.feature_names) == list(features.columns),
            f"{name}: persisted fit-scope guard disagrees with the approved partition")
    classifier_type = (
        DummyClassifier if name in BASELINES else LogisticRegression if logistic
        else HistGradientBoostingClassifier
    )
    require(isinstance(classifier, classifier_type), f"{name}: unexpected fitted estimator")
    for key, value in settings.items():
        if key != "add_indicator":
            same(classifier.get_params()[key], value, f"{name}.{key}")
    validation_features = features.iloc[validation]
    independent_score_max_difference = None
    if logistic:
        imputer, scaler = model.named_steps["imputer"], model.named_steps["scaler"]
        require(isinstance(imputer, SimpleImputer) and isinstance(scaler, StandardScaler)
                and imputer.strategy == "median" and imputer.keep_empty_features
                and imputer.add_indicator == settings["add_indicator"],
                f"{name}: unexpected fitted logistic preprocessing")
        training_values = features.iloc[fit]
        medians = training_values.median(axis=0).fillna(0).to_numpy()
        require(np.allclose(medians, imputer.statistics_), f"{name}: fitted medians disagree with fit rows")
        require(np.all(scaler.n_samples_seen_ == len(fit)), f"{name}: scaler fit row count")
        transformed = model[:-1].transform(validation_features)
        require(all(np.isfinite(values).all() for values in
                    (transformed, classifier.coef_, classifier.intercept_)),
                f"{name}: nonfinite transformed values or fitted coefficients")
        # einsum avoids sklearn's safe_sparse_dot prediction path on this host.
        decision = np.einsum("ij,j->i", transformed, classifier.coef_[0]) + classifier.intercept_[0]
        require(np.isfinite(decision).all(), f"{name}: nonfinite independent logistic decisions")
        independent_scores = expit(decision)
        require(np.allclose(expected_scores, independent_scores, rtol=1e-11, atol=1e-13),
                f"{name}: independent logistic score calculation disagrees")
        independent_score_max_difference = float(np.max(np.abs(expected_scores - independent_scores)))
    require(np.array_equal(model.classes_, [0, 1]), f"{name}: positive class position")
    with warnings.catch_warnings(record=True) as captured:
        warnings.simplefilter("always")
        scores = model.predict_proba(validation_features)[:, 1]
    require(np.allclose(expected_scores, scores, rtol=1e-12, atol=1e-14),
            f"{name}: persisted-model predictions disagree")
    replay_warnings = [{"category": flag.category.__name__, "message": str(flag.message)}
                       for flag in captured]
    return replay_warnings, independent_score_max_difference


def verify_access(phase):
    access = read_json(ARTIFACTS / "evidence" / f"access-{phase}.json")
    stage = {"data": "src.data", "modeling": "src.modeling"}[phase]
    require(access["stage"] == stage and access["status"] == "passed" and access["denied"] == []
            and access["opened_read_only"] == ["aps_failure_training_set.csv"],
            f"{phase}: raw-file access evidence disagrees with training-only policy")


def main():
    from src.data import load_training

    protocol = read_json(PROTOCOL_PATH)
    audit = read_json(ARTIFACTS / "audit.json")
    report = read_json(ARTIFACTS / "development.json")
    require((protocol["false_positive_cost"], protocol["false_negative_cost"]) == (10, 500),
            "official metric costs disagree with the frozen protocol")
    tie_order, candidates = protocol["model_tie_order"], report["candidates"]
    require(set(tie_order) == set(candidates) == set(protocol["candidates"]) == EXPECTED_CANDIDATES,
            "candidate panel differs from the predeclared panel")
    same(report["criterion"], protocol["primary_selection"], "model selection criterion")
    model_file, split_file, prediction_file = (PRIVATE / name for name in (
        "models.joblib", "splits.npz", "development-predictions.npz"))
    recorded = report["provenance"]
    expected_digests = {"protocol_sha256": sha256(PROTOCOL_PATH),
                        "models_sha256": sha256(model_file), "splits_sha256": sha256(split_file),
                        "predictions_sha256": sha256(prediction_file),
                        "source_sha256": {name: sha256(ROOT / "src" / name)
                                          for name in ("modeling.py", "fit_scope.py")}}
    for key, digest in expected_digests.items():
        same(recorded[key], digest, f"modeling provenance {key}")
    for phase in ("data", "modeling"):
        verify_access(phase)
    features, labels, provenance = load_training()
    same(report["training_provenance"], provenance, "modeling training provenance")
    y = labels.to_numpy()
    fit, validation, folds, outer = verify_audit(features, labels, y, provenance, audit, split_file, protocol)
    same(report["fit_rows"], len(fit), "model fitting row count")
    same(report["validation_rows"], len(validation), "model validation row count")
    models = joblib.load(model_file)
    require(set(models) == set(candidates), "model snapshot is missing candidates")
    costs, fit_warnings, replay_warnings, logistic_score_differences = {}, {}, {}, {}
    prediction_keys = {"y", "validation", *candidates}
    prediction_keys.update(f"cv{i}_{name}" for i in range(len(folds)) for name in candidates)
    with np.load(prediction_file, allow_pickle=False) as predictions, threadpool_limits(limits=2):
        require(set(predictions.files) == prediction_keys, "unexpected or incomplete prediction artifact")
        require(np.array_equal(predictions["validation"], validation)
                and np.array_equal(predictions["y"], y[validation]),
                "stored prediction rows or labels disagree with the official training data")
        for name in tie_order:
            candidate, scores = candidates[name], predictions[name]
            costs[name] = verify_candidate_metrics(name, candidate, y[validation], scores)
            fit_warnings[name] = verify_scope(candidate["fit_scope"], fit, validation, name)
            fit_warnings[name].extend(verify_cv(candidate["cv"], y, folds, predictions, name))
            replay_warnings[name], independent_difference = verify_saved_pipeline(
                name, models[name], protocol["candidates"][name], features, fit, validation, scores
            )
            if independent_difference is not None:
                logistic_score_differences[name] = independent_difference
    winner = verify_winner(report["selected_model"], costs, tie_order)
    checks = {
        "decision": "pass",
        "outer_partitions": outer,
        "fit_and_validation_coverage": len(fit) + len(validation),
        "cv_folds_verified": len(folds),
        "verified_cost": costs,
        "selected_model": winner,
        "selected_threshold": candidates[winner]["threshold"],
        "verified_estimator_warnings": fit_warnings,
        "estimator_prediction_replay_warnings": replay_warnings,
        "independent_logistic_score_matches": {
            name: True for name in logistic_score_differences
        },
        "independent_logistic_score_max_absolute_differences": logistic_score_differences,
        "cv_metrics_reconciled_to_saved_scores": True,
        "findings": [
            "Reconstructed outer and CV confusion and ranking metrics for every candidate from saved scores.",
            "Independently reproduced each threshold minimum with all ROC decision boundaries.",
            "Reproduced the validation scores using the locally retained pipeline snapshots.",
            "Recomputed both logistic validation score arrays from finite fitted coefficients and transformed features with einsum and expit.",
            "Matched all fold and outer scope hashes; independently checked stratification and duplicate isolation.",
            "Verified the modeling and data audit hooks recorded only the expected training input.",
        ],
        "limits": [
            "The Python audit hook records in-process opens. Broader agent access is controlled by the task instructions.",
            "Anonymized counters provide no reliable entity ID or timestamp, so broader independence is unverified.",
            "The selected development validation estimates share data with model and threshold selection.",
        ],
        "evidence_sha256": {
            "audit.json": sha256(ARTIFACTS / "audit.json"),
            "development.json": sha256(ARTIFACTS / "development.json"),
            "protocol.json": sha256(PROTOCOL_PATH),
            "split_manifest": sha256(split_file),
            "model_predictions": sha256(prediction_file),
        },
    }
    write_json(ARTIFACTS / "evidence" / "verification.json", checks)
    print(f"Verified {len(costs)} candidate policies, {len(folds)} CV folds per candidate, and {len(y):,} row IDs.")
    print(f"Selected {winner} at {candidates[winner]['threshold']} with development cost {costs[winner]:,}.")


if __name__ == "__main__":
    main()
