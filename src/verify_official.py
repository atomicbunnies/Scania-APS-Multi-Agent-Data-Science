"""Independently verify the locked official hold-out aggregate results.

This module never fits a model, searches a threshold, or writes row-level
predictions. It replays the frozen panel once for verification and publishes
only aggregate checks.
"""

import warnings

import joblib
import numpy as np
from scipy.special import expit

from src.common import ARTIFACTS, PRIVATE, ROOT, read_json, sha256, write_json
from src.data import parse_aps_csv
from src.verify_development import reconstruct_metrics, require, same


LOCK = ARTIFACTS / "final-lock.json"
RESULT = ARTIFACTS / "official-holdout.json"
ATTEMPT = PRIVATE / "official-holdout-attempt.json"
OUTPUT = ARTIFACTS / "evidence" / "official-verification.json"


def warning_records(captured):
    return [
        {"category": item.category.__name__, "message": str(item.message)}
        for item in captured
    ]


def main():
    lock_digest_before = sha256(LOCK)
    lock = read_json(LOCK)
    result = read_json(RESULT)
    attempt = read_json(ATTEMPT)
    require(lock["schema"] == 1, "unexpected evaluation-lock schema")
    require(result["lock_sha256"] == attempt["lock_sha256"] == lock_digest_before,
            "result, attempt marker, and lock identities disagree")
    require(attempt["status"] == "completed", "official scoring attempt did not complete")
    require(len(lock["inputs"]) == 19, "unexpected pinned-input count")
    for relative, expected in lock["inputs"].items():
        require(sha256(ROOT / relative) == expected, f"frozen input mismatch: {relative}")

    model_path = ROOT / lock["models"]
    model_digest_before = sha256(model_path)
    require(model_digest_before == lock["inputs"][lock["models"]], "model snapshot mismatch")
    with warnings.catch_warnings(record=True) as captured_load:
        warnings.simplefilter("always")
        models = joblib.load(model_path)

    source = lock["official_input"]
    payload = (ROOT / source["path"]).read_bytes()
    require(sha256(ROOT / source["path"]) == source["sha256"], "hold-out digest mismatch")
    features, labels, preamble_lines = parse_aps_csv(payload, expected_rows=source["rows"])
    y = labels.to_numpy()
    require(features.columns.tolist() == lock["features"], "hold-out feature order mismatch")
    require(features.shape == (source["rows"], len(lock["features"])), "hold-out shape mismatch")
    require(features.index.is_unique and features.index.equals(labels.index),
            "hold-out row identities are invalid")
    require(set(np.unique(y)) == {0, 1}, "hold-out labels are not binary")
    require(result["rows"] == len(y) and result["selected_model"] == lock["selected_model"],
            "reported row count or selected model disagrees with lock")
    require(result["panel"].keys() == lock["panel"].keys(), "reported panel differs from lock")

    verified, replay_warnings, numerical = {}, {}, {}
    for name, threshold in lock["panel"].items():
        model = models[name]
        scope = model.named_steps["fit_scope"]
        classifier = model.named_steps["classifier"]
        require(tuple(scope.feature_names) == tuple(lock["features"]),
                f"{name}: fitted feature policy mismatch")
        require(np.array_equal(classifier.classes_, [0, 1]), f"{name}: class order mismatch")
        for key, expected in lock["candidate_parameters"][name].items():
            if key == "add_indicator":
                require(model.named_steps["imputer"].add_indicator == expected,
                        f"{name}: missing-indicator policy mismatch")
            else:
                require(classifier.get_params()[key] == expected, f"{name}.{key} mismatch")
        with warnings.catch_warnings(record=True) as captured:
            warnings.simplefilter("always")
            scores = model.predict_proba(features)[:, list(classifier.classes_).index(1)]
        require(scores.shape == y.shape and np.isfinite(scores).all(),
                f"{name}: invalid prediction coverage or nonfinite probabilities")
        require(np.all((scores >= 0) & (scores <= 1)), f"{name}: probabilities outside [0, 1]")
        metrics = reconstruct_metrics(y, scores, threshold)
        same(result["panel"][name], metrics, f"official panel {name}")
        require(metrics["tn"] + metrics["fp"] + metrics["fn"] + metrics["tp"] == len(y),
                f"{name}: confusion matrix does not cover the hold-out")
        require(metrics["cost"] == 10 * metrics["fp"] + 500 * metrics["fn"],
                f"{name}: cost does not match the official formula")
        verified[name] = metrics
        replay_warnings[name] = warning_records(captured)

        if name == "logistic_balanced":
            transformed = model[:-1].transform(features)
            require(np.isfinite(transformed).all(), "logistic transformed features are nonfinite")
            decision = (np.einsum("ij,j->i", transformed, classifier.coef_[0])
                        + classifier.intercept_[0])
            alternate = expit(decision)
            require(np.isfinite(alternate).all(), "independent logistic probabilities are nonfinite")
            alternate_metrics = reconstruct_metrics(y, alternate, threshold)
            disagreements = int(np.count_nonzero((scores >= threshold) != (alternate >= threshold)))
            numerical[name] = {
                "method": "NumPy einsum plus SciPy expit, avoiding sklearn safe_sparse_dot",
                "maximum_absolute_probability_difference": float(np.max(np.abs(scores - alternate))),
                "threshold_decision_disagreements": disagreements,
                "reported_cost": metrics["cost"],
                "alternate_arithmetic_cost": alternate_metrics["cost"],
                "alternate_arithmetic_confusion": {
                    key: alternate_metrics[key] for key in ("tn", "fp", "fn", "tp")
                },
            }
            require(np.allclose(scores, alternate, rtol=1e-11, atol=1e-13),
                    "logistic probabilities disagree with independent arithmetic")

    require(lock["selected_threshold"] == 0.08521845204385863,
            "selected threshold changed after development")
    require(lock["selected_model"] == "hist_balanced", "selected model changed after development")
    require(sha256(model_path) == model_digest_before, "model snapshot changed during verification")
    require(sha256(LOCK) == lock_digest_before, "evaluation lock changed during verification")
    baseline_cost = verified["all_negative"]["cost"]
    winner_cost = verified[lock["selected_model"]]["cost"]
    report = {
        "decision": "pass",
        "method": "Independent replay of the frozen panel with sklearn metric reconstruction; no fit, threshold search, or row-level output.",
        "lock_sha256": lock_digest_before,
        "pinned_inputs_verified": len(lock["inputs"]),
        "model_sha256_before_and_after": model_digest_before,
        "dataset": {
            "path": source["path"],
            "sha256": source["sha256"],
            "bytes": len(payload),
            "preamble_lines": preamble_lines,
            "rows": len(y),
            "predictors": features.shape[1],
            "positives": int(np.count_nonzero(y)),
            "negatives": int(np.count_nonzero(y == 0)),
        },
        "selected_model": lock["selected_model"],
        "selected_threshold": lock["selected_threshold"],
        "panel_metrics_verified": verified,
        "selected_cost_reduction_vs_all_negative": 1 - winner_cost / baseline_cost,
        "warnings": {
            "model_load": warning_records(captured_load),
            "prediction_replay": replay_warnings,
            "logistic_numerical_check": numerical,
        },
        "checks": {
            "dataset_integrity": True,
            "frozen_inputs_and_models": True,
            "prediction_coverage_and_validity": True,
            "confusion_totals": True,
            "metrics_reconstructed": True,
            "costs_reconstructed": True,
            "locked_protocol_followed": True,
            "no_fit_or_threshold_search": True,
        },
    }
    write_json(OUTPUT, report)
    print(f"Official verification: {report['decision']}")
    print(f"Verified {len(verified)} locked policies on {len(y)} rows")
    print(f"Selected cost reduction vs all-negative: {report['selected_cost_reduction_vs_all_negative']:.2%}")
    for name, records in replay_warnings.items():
        print(f"{name}: {len(records)} prediction warning(s)")
    check = numerical["logistic_balanced"]
    print("Logistic alternate arithmetic: max probability difference "
          f"{check['maximum_absolute_probability_difference']:.3e}, "
          f"decision disagreements {check['threshold_decision_disagreements']}, "
          f"cost {check['alternate_arithmetic_cost']}")


if __name__ == "__main__":
    main()
