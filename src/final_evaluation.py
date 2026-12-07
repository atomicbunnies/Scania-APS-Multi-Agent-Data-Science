"""One locked official scoring pass after explicit authorization.

Phase 2 can import this module for synthetic gate tests. Importing it
neither loads models nor reads any dataset.
"""

import argparse
import hashlib
import os

from src.common import ARTIFACTS, PRIVATE, ROOT, read_json, sha256, write_json

LOCK = ARTIFACTS / "final-lock.json"
ATTEMPT = PRIVATE / "official-holdout-attempt.json"
OUTPUT = ARTIFACTS / "official-holdout.json"


def verify_release(lock_path, approval_path, root=ROOT):
    lock_before = sha256(lock_path)
    lock = read_json(lock_path)
    if sha256(lock_path) != lock_before or lock.get("schema") != 1:
        raise ValueError("expected an unchanged schema-1 evaluation lock")
    approval = read_json(approval_path)
    if (
        approval.get("authorization") != "official-holdout-evaluation"
        or approval.get("lock_sha256") != lock_before
        or not str(approval.get("approval_reference", "")).strip()
    ):
        raise PermissionError("explicit user approval for this exact lock is required")
    for relative, expected in lock["inputs"].items():
        path = (root / relative).resolve()
        if not path.is_relative_to(root.resolve()) or sha256(path) != expected:
            raise ValueError(f"frozen input mismatch: {relative}")
    if lock["review"] not in lock["inputs"]:
        raise ValueError("independent review must be a frozen input")
    report = read_json(root / lock["review"])
    if report.get("decision") != "pass":
        raise PermissionError("independent review has not approved the development evidence")
    return lock, lock_before


def claim_attempt(path, lock_digest):
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
        stream.write('{"status":"started","lock_sha256":"' + lock_digest + '"}\n')
        stream.flush()
        os.fsync(stream.fileno())


def score_official(lock):
    import joblib

    from src.data import parse_aps_csv
    from src.modeling import classification_metrics

    # Load only the locally produced model file whose digest passed verify_release.
    source = lock["official_input"]
    if lock["models"] not in lock["inputs"]:
        raise ValueError("fitted models must be a frozen input")
    if source["path"] != "data/raw/aps_failure_test_set.csv" or source["rows"] != 16_000:
        raise ValueError("unexpected official hold-out identity")
    models = joblib.load(ROOT / lock["models"])
    payload = (ROOT / source["path"]).read_bytes()
    if hashlib.sha256(payload).hexdigest() != source["sha256"]:
        raise ValueError("official hold-out checksum mismatch")
    X, y, _ = parse_aps_csv(payload, expected_rows=source["rows"])
    if X.columns.tolist() != lock["features"]:
        raise ValueError("official schema differs from the frozen feature policy")
    results = {}
    for name, threshold in lock["panel"].items():
        model = models[name]
        positive_column = list(model.classes_).index(1)
        scores = model.predict_proba(X)[:, positive_column]
        results[name] = classification_metrics(y.to_numpy(), scores, threshold)
    return {"selected_model": lock["selected_model"], "rows": len(y), "panel": results}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--approval", required=True, help="Private, user-authorized release record")
    args = parser.parse_args()
    lock, digest = verify_release(LOCK, args.approval)
    if OUTPUT.exists():
        raise SystemExit("official results already exist")
    claim_attempt(ATTEMPT, digest)
    try:
        result = score_official(lock)
        result["lock_sha256"] = digest
        write_json(OUTPUT, result)
        write_json(ATTEMPT, {"status": "completed", "lock_sha256": digest})
    except Exception as exc:
        write_json(ATTEMPT, {
            "status": "failed", "lock_sha256": digest, "failure_type": type(exc).__name__
        })
        raise


if __name__ == "__main__":
    main()
