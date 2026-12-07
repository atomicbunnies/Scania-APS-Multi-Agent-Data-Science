"""Fit and compare the preregistered candidates using development data only."""

import os
import platform
import resource
import sys
import tempfile
import time
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from src.common import ARTIFACTS, PRIVATE, PROTOCOL_PATH, ROOT, read_json, sha256, write_json
from src.fit_scope import FitScope, index_digest


FP_COST = 10
FN_COST = 500
ALL_NEGATIVE = "all_negative"
ALL_POSITIVE = "all_positive"
CV_THRESHOLD = 0.5


def _validate_scores(y, scores):
    labels = np.asarray(y)
    scores = np.asarray(scores, dtype=float)
    if labels.ndim != 1 or scores.shape != labels.shape or not labels.size:
        raise ValueError("labels and scores must be nonempty aligned vectors")
    if not np.isin(labels, [0, 1]).all():
        raise ValueError("labels must use the binary 0/1 encoding")
    if not np.isfinite(scores).all() or np.any((scores < 0) | (scores > 1)):
        raise ValueError("scores must be probabilities between 0 and 1")
    return labels, scores


def _decisions(scores, threshold):
    if threshold == ALL_NEGATIVE:
        return np.zeros(len(scores), dtype=bool)
    if threshold == ALL_POSITIVE:
        return np.ones(len(scores), dtype=bool)
    if not isinstance(threshold, (int, float)) or not 0 <= threshold <= 1:
        raise ValueError("threshold must be a probability or a named constant endpoint")
    return scores >= threshold


def classification_metrics(y, scores, threshold):
    """Compute threshold metrics and probability-ranking diagnostics."""
    labels, scores = _validate_scores(y, scores)
    decisions = _decisions(scores, threshold)
    positive = labels == 1
    n = len(labels)
    positives = int(positive.sum())
    tp = int(np.count_nonzero(positive & decisions))
    fp = int(np.count_nonzero(~positive & decisions))
    fn = positives - tp
    tn = n - positives - fp
    cost = FP_COST * fp + FN_COST * fn
    both_classes = 0 < positives < n
    return {
        "n": n, "positives": positives, "tn": tn, "fp": fp, "fn": fn, "tp": tp,
        "accuracy": (tp + tn) / n,
        "precision": tp / (tp + fp) if tp + fp else 0.0,
        "recall": tp / positives if positives else 0.0,
        "f1": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0,
        "roc_auc": float(roc_auc_score(labels, scores)) if both_classes else None,
        "average_precision": float(average_precision_score(labels, scores)) if both_classes else None,
        "cost": cost,
        "cost_per_record": cost / n,
    }


def _threshold_options(labels, scores):
    """Return each tied-score decision boundary once and include both endpoints."""
    order = np.argsort(-scores, kind="stable")
    sorted_scores = scores[order]
    sorted_labels = labels[order]
    ends = np.flatnonzero(np.r_[sorted_scores[:-1] != sorted_scores[1:], True])
    cumulative_tp = np.cumsum(sorted_labels, dtype=int)
    positives = int(cumulative_tp[-1])
    negatives = len(labels) - positives
    yield ALL_NEGATIVE, 0, positives, 0
    for end in ends:
        tp = int(cumulative_tp[end])
        yield float(sorted_scores[end]), int(end + 1 - tp), positives - tp, tp
    yield ALL_POSITIVE, negatives, 0, positives


def _threshold_rank(option):
    threshold, fp, fn, _ = option
    if threshold == ALL_NEGATIVE:
        numeric = float("inf")
    elif threshold == ALL_POSITIVE:
        numeric = -float("inf")
    else:
        numeric = threshold
    return FP_COST * fp + FN_COST * fn, fn, -numeric


def select_threshold(y, scores):
    """Minimize validation cost, followed by fewer FN and a higher threshold."""
    labels, scores = _validate_scores(y, scores)
    threshold, fp, fn, tp = min(_threshold_options(labels, scores), key=_threshold_rank)
    return {
        "threshold": threshold, "fp": fp, "fn": fn, "tp": tp,
        "cost": FP_COST * fp + FN_COST * fn,
    }


def make_pipeline(name, settings, allowed_ids, feature_names, seed):
    steps = [("fit_scope", FitScope(tuple(allowed_ids), tuple(feature_names)))]
    parameters = settings.copy()
    if name in {ALL_NEGATIVE, ALL_POSITIVE}:
        estimator = DummyClassifier(**parameters)
    elif name.startswith("logistic_"):
        indicator = parameters.pop("add_indicator")
        steps.extend([
            ("imputer", SimpleImputer(strategy="median", keep_empty_features=True, add_indicator=indicator)),
            ("scaler", StandardScaler()),
        ])
        estimator = LogisticRegression(random_state=seed, solver="lbfgs", **parameters)
    elif name.startswith("hist_"):
        estimator = HistGradientBoostingClassifier(random_state=seed, **parameters)
    else:
        raise ValueError(f"unknown preregistered model: {name}")
    return Pipeline([*steps, ("classifier", estimator)])


def _check_partition(first, second, universe, y, max_delta):
    combined = np.concatenate((first, second))
    if not len(first) or not len(second) or not np.array_equal(np.sort(combined), np.sort(universe)):
        raise ValueError("partition rows overlap, are missing, or are out of scope")
    prevalence = float(y.loc[universe].mean())
    for subset in (first, second):
        labels = y.loc[subset]
        if labels.nunique() != 2 or abs(float(labels.mean()) - prevalence) > max_delta:
            raise ValueError("partition class proportions exceed the preregistered tolerance")


def _load_partition_manifest(X, y, protocol):
    with np.load(PRIVATE / "splits.npz", allow_pickle=False) as archive:
        fit = archive["fit"]
        validation = archive["validation"]
        folds = [(archive[f"cv{i}_fit"], archive[f"cv{i}_validation"])
                 for i in range(protocol["cv_folds"])]
    tolerance = protocol["maximum_absolute_positive_prevalence_delta"]
    _check_partition(fit, validation, X.index.to_numpy(), y, tolerance)
    for fold_fit, fold_validation in folds:
        _check_partition(fold_fit, fold_validation, fit, y, tolerance)
    if not np.array_equal(np.sort(np.concatenate([part for _, part in folds])), np.sort(fit)):
        raise ValueError("CV validation folds must cover each fitting row exactly once")
    return fit, validation, folds


def _fit_score(name, settings, X, y, fit, validation, seed):
    pipeline = make_pipeline(name, settings, fit, X.columns, seed)
    with warnings.catch_warnings(record=True) as captured:
        warnings.simplefilter("always", ConvergenceWarning)
        pipeline.fit(X.loc[fit], y.loc[fit])
    guard = pipeline.named_steps["fit_scope"]
    if guard.fit_count_ != len(fit) or guard.fit_ids_sha256_ != index_digest(fit):
        raise ValueError("recorded preprocessing fit scope is incomplete")
    classes = pipeline.named_steps["classifier"].classes_
    if not np.array_equal(classes, [0, 1]):
        raise ValueError("unexpected classifier class order")
    scores = pipeline.predict_proba(X.loc[validation])[:, 1]
    _validate_scores(y.loc[validation], scores)
    return pipeline, scores, {
        "fit_rows": guard.fit_count_, "fit_ids_sha256": guard.fit_ids_sha256_,
        "validation_rows": len(validation), "validation_ids_sha256": index_digest(validation),
        "warnings": [str(item.message) for item in captured],
    }


def _summarize_folds(folds):
    metrics = ["accuracy", "precision", "recall", "f1", "roc_auc",
               "average_precision", "cost", "cost_per_record"]
    values = {key: [row["metrics"][key] for row in folds] for key in metrics}
    return {
        "threshold": CV_THRESHOLD, "folds": folds,
        "mean": {key: float(np.mean(series)) for key, series in values.items()},
        "std": {key: float(np.std(series, ddof=1)) for key, series in values.items()},
    }


def _fit_candidates(X, y, protocol, fit, validation, splits):
    labels = y.loc[validation].to_numpy()
    candidates, pipelines, score_arrays = {}, {}, {}
    for name, settings in protocol["candidates"].items():
        print(f"Evaluating {name}", flush=True)
        folds = []
        for number, (fold_fit, fold_validation) in enumerate(splits):
            _, fold_scores, checked = _fit_score(
                name, settings, X, y, fold_fit, fold_validation, protocol["seed"]
            )
            fold_metrics = classification_metrics(y.loc[fold_validation], fold_scores, CV_THRESHOLD)
            folds.append({"fold": number, "metrics": fold_metrics, "fit_scope": checked})
            score_arrays[f"cv{number}_{name}"] = fold_scores
        pipeline, scores, checked = _fit_score(name, settings, X, y, fit, validation, protocol["seed"])
        proposed = select_threshold(labels, scores)
        threshold = name if name in {ALL_NEGATIVE, ALL_POSITIVE} else proposed["threshold"]
        tuned = classification_metrics(labels, scores, threshold)
        if name not in {ALL_NEGATIVE, ALL_POSITIVE}:
            if any(tuned[key] != proposed[key] for key in ("fp", "fn", "tp", "cost")):
                raise ValueError("sweep results disagree with evaluated threshold")
        candidates[name] = {
            "threshold": threshold, "tuned": tuned,
            "default": classification_metrics(labels, scores, CV_THRESHOLD),
            "cv": _summarize_folds(folds), "fit_scope": checked,
            "sweep": {"boundaries": int(np.unique(scores).size) + 2, "minimum_unrestricted": proposed},
        }
        pipelines[name] = pipeline
        score_arrays[name] = scores
    return candidates, pipelines, score_arrays


def _write_figure(candidates, selected, validation_labels, selected_scores):
    mpl_cache = PRIVATE / "mplconfig"
    mpl_cache.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("MPLCONFIGDIR", str(mpl_cache))
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    names = list(candidates)
    positions = np.arange(len(names))
    tuned = [candidate["tuned"]["cost"] for candidate in candidates.values()]
    default = [candidate["default"]["cost"] for candidate in candidates.values()]
    tp = [candidate["tuned"]["tp"] for candidate in candidates.values()]
    fp = [candidate["tuned"]["fp"] for candidate in candidates.values()]
    labels = [name.replace("_", " ") for name in names]
    fig, (cost_ax, trade_ax, threshold_ax) = plt.subplots(
        1, 3, figsize=(16, 4.5), layout="constrained"
    )
    cost_ax.barh(positions - 0.17, default, 0.32, label="Fixed 0.50", color="#aebdca")
    cost_ax.barh(positions + 0.17, tuned, 0.32, label="Chosen policy", color="#167d82")
    cost_ax.set(yticks=positions, yticklabels=labels, xlabel="Misclassification cost", title="Development validation")
    cost_ax.invert_yaxis()
    cost_ax.legend(frameon=False)
    trade_ax.scatter(fp, tp, c=np.arange(len(names)), cmap="viridis", s=80)
    for i, (x, y) in enumerate(zip(fp, tp, strict=True), start=1):
        trade_ax.annotate(str(i), (x, y), xytext=(5, 4), textcoords="offset points")
    trade_ax.set(xlabel="False inspections (FP)", ylabel="APS failures detected (TP)",
                 title="Chosen operating points, candidates 1–6 as listed")
    trade_ax.margins(x=0.10, y=0.15)
    curve = sorted(
        (threshold, FP_COST * fp + FN_COST * fn)
        for threshold, fp, fn, _ in _threshold_options(validation_labels, selected_scores)
        if isinstance(threshold, float)
    )
    thresholds, costs = zip(*curve, strict=True)
    threshold_ax.step(thresholds, costs, where="pre", color="#23678c")
    winner = candidates[selected]
    threshold = winner["threshold"]
    if isinstance(threshold, (int, float)):
        threshold_ax.scatter([threshold], [winner["tuned"]["cost"]], color="#a43d00",
                             label="Chosen threshold", zorder=3)
        threshold_ax.legend(frameon=False)
    threshold_ax.set(xlabel="Positive-score threshold", ylabel="Misclassification cost",
                     title=f"Cost sweep for {selected.replace('_', ' ')}")
    for axis in (cost_ax, trade_ax, threshold_ax):
        axis.grid(alpha=0.25, axis="x")
        axis.set_axisbelow(True)
    fig.savefig(ARTIFACTS / "development.png", dpi=140)
    plt.close(fig)


def main():
    from src.data import load_training

    start = time.perf_counter()
    protocol = read_json(PROTOCOL_PATH)
    if (protocol["false_positive_cost"], protocol["false_negative_cost"]) != (FP_COST, FN_COST):
        raise ValueError("metric constants disagree with the preregistered protocol")
    names = protocol["model_tie_order"]
    if len(names) != 6 or set(names) != set(protocol["candidates"]):
        raise ValueError("candidate panel must match the six preregistered entries")
    X, y, training = load_training()
    if "class" in X or not y.index.equals(X.index) or not X.index.is_unique:
        raise ValueError("predictors or index disagree with the data contract")
    approved_audit = read_json(ARTIFACTS / "audit.json")
    if (
        approved_audit["split"]["manifest_sha256"] != sha256(PRIVATE / "splits.npz")
        or approved_audit["features"] != X.columns.tolist()
    ):
        raise ValueError("split archive or features differ from the approved data-stage artifacts")
    fit, validation, folds = _load_partition_manifest(X, y, protocol)
    with threadpool_limits(limits=2):
        candidates, models, scores = _fit_candidates(X, y, protocol, fit, validation, folds)
    selected = min(names, key=lambda name: (candidates[name]["tuned"]["cost"], names.index(name)))
    PRIVATE.mkdir(parents=True, exist_ok=True)
    model_path = PRIVATE / "models.joblib"
    prediction_path = PRIVATE / "development-predictions.npz"
    with tempfile.TemporaryDirectory(dir=PRIVATE) as staging:
        staged_models = Path(staging) / model_path.name
        staged_predictions = Path(staging) / prediction_path.name
        joblib.dump(models, staged_models, compress=3)
        np.savez_compressed(staged_predictions, y=y.loc[validation].to_numpy(), validation=validation, **scores)
        os.replace(staged_models, model_path)
        os.replace(staged_predictions, prediction_path)
    _write_figure(candidates, selected, y.loc[validation].to_numpy(), scores[selected])
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    rss_bytes = rss if sys.platform == "darwin" else rss * 1024
    write_json(ARTIFACTS / "development.json", {
        "selected_model": selected,
        "criterion": protocol["primary_selection"],
        "interpretation": "Tuned metrics from the model-selection partition.",
        "candidates": candidates,
        "fit_rows": len(fit), "validation_rows": len(validation),
        "training_provenance": training,
        "provenance": {
            "protocol_sha256": sha256(PROTOCOL_PATH),
            "splits_sha256": sha256(PRIVATE / "splits.npz"),
            "models_sha256": sha256(model_path),
            "predictions_sha256": sha256(prediction_path),
            "source_sha256": {name: sha256(ROOT / "src" / name)
                              for name in ("modeling.py", "fit_scope.py")},
            "python": platform.python_version(),
            "libraries": {"numpy": np.__version__, "pandas": pd.__version__, "scikit_learn": sklearn.__version__},
            "threads": 2,
        },
        "resource_usage": {
            "model_stage_wall_seconds": round(time.perf_counter() - start, 3),
            "model_stage_peak_rss_bytes": rss_bytes,
            "source": "perf_counter and getrusage RUSAGE_SELF",
        },
    })
    chosen = candidates[selected]
    print(f"Selected {selected} at {chosen['threshold']}; validation cost={chosen['tuned']['cost']}")


if __name__ == "__main__":
    main()
