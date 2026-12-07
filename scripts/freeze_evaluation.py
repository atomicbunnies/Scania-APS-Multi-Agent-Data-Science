"""Record the reviewed Phase 2 configuration without opening any data file."""

from src.common import ARTIFACTS, PROTOCOL_PATH, ROOT, read_json, sha256, write_json

EVIDENCE = ARTIFACTS / "evidence"
MODELS = "artifacts/private/models.joblib"
REVIEW = "artifacts/evidence/stage-review.json"
LOCK = ARTIFACTS / "final-lock.json"


def main():
    review = read_json(ROOT / REVIEW)
    if review.get("decision") != "pass":
        raise ValueError("independent review must pass before writing the final lock")
    protocol = read_json(PROTOCOL_PATH)
    development = read_json(ARTIFACTS / "development.json")
    audit = read_json(ARTIFACTS / "audit.json")
    selected = development["selected_model"]
    panel_names = dict.fromkeys([selected, "all_negative", "all_positive", "logistic_balanced"])
    panel = {name: development["candidates"][name]["threshold"] for name in panel_names}
    training_source = "data/raw/aps_failure_training_set.csv"
    test_source = "data/raw/aps_failure_test_set.csv"
    published_digests = {}
    for line in (ROOT / "data/checksums.sha256").read_text(encoding="utf-8").splitlines():
        digest, path = line.split(maxsplit=1)
        published_digests[path] = digest
    if published_digests[training_source] != protocol["training_sha256"]:
        raise ValueError("protocol and source manifest disagree about training bytes")
    if len(audit["features"]) != 170 or "class" in audit["features"]:
        raise ValueError("invalid feature policy")
    frozen_files = [
        "workflow/protocol.json", "requirements.txt", "data/checksums.sha256",
        "src/common.py", "src/data.py", "src/modeling.py", "src/fit_scope.py",
        "src/final_evaluation.py", "src/guard.py", "src/verify_development.py",
        "artifacts/audit.json",
        "artifacts/development.json", "artifacts/private/splits.npz",
        "artifacts/evidence/access-data.json", "artifacts/evidence/access-modeling.json",
        "artifacts/evidence/access-review.json", "artifacts/evidence/verification.json",
        MODELS, REVIEW,
    ]
    frozen_hashes = {name: sha256(ROOT / name) for name in frozen_files}
    write_json(LOCK, {
        "schema": 1,
        "state": "pending explicit user authorization",
        "selected_model": selected,
        "selected_threshold": panel[selected],
        "panel": panel,
        "candidate_parameters": {name: protocol["candidates"][name] for name in panel},
        "feature_policy": "Use the following ordered predictors. Exclude the class column; map pos to 1 and neg to 0; lowercase na is missing.",
        "features": audit["features"],
        "preprocessing": {
            "logistic": "Median imputation, optional missing indicators as configured, standard scaling",
            "histogram_boosting": "Native missing-value splits",
            "all_models": "Load the reviewed fitted development Pipeline. No refit, feature search or threshold changes."
        },
        "threshold_rule": protocol["threshold_rule"],
        "fit_policy": protocol["fit_policy"],
        "metrics": {
            "cost": "10 * FP + 500 * FN; also report cost per record",
            "accuracy": "(TP + TN) / N",
            "precision": "TP / (TP + FP); zero if no predicted positives",
            "recall": "TP / (TP + FN)",
            "f1": "Harmonic mean of precision and recall",
            "roc_auc": "Area under the receiver operating characteristic curve",
            "average_precision": "Sum of precision weighted by successive increases in recall",
            "confusion_counts": "Report TN, FP, FN and TP with APS-related fault positive"
        },
        "review": REVIEW,
        "models": MODELS,
        "official_input": {
            "path": test_source,
            "sha256": published_digests[test_source],
            "digest_provenance": "Phase 1 checksum manifest. Bytes were not opened by this script.",
            "rows": 16000
        },
        "inputs": frozen_hashes,
    })
    print(f"{LOCK.relative_to(ROOT)} SHA-256 {sha256(LOCK)}")


if __name__ == "__main__":
    main()
