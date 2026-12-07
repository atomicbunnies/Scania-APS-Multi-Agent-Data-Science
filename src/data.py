"""Read the verified APS training data and prepare reproducible development splits."""

import csv
import hashlib
import io
import os
import re

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold

from src.common import ARTIFACTS, PRIVATE, PROTOCOL_PATH, ROOT, read_json, sha256, write_json
from src.guard import TRAINING_NAME

TRAINING_PATH = ROOT / "data" / "raw" / TRAINING_NAME
TRAINING_ROWS = 60_000
PREDICTOR_COUNT = 170
PREAMBLE_LINES = 20
LABELS = {"neg": 0, "pos": 1}
NUMERIC_TOKEN = re.compile(r"[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?").fullmatch
SPLITS_PATH = PRIVATE / "splits.npz"


def parse_aps_csv(payload: bytes, expected_rows: int):
    """Parse APS bytes after source identity has been checked by the caller."""
    # Ignore the prose preamble as bytes. Some upstream notice text is Latin-1.
    with io.BytesIO(payload) as stream:
        for _ in range(PREAMBLE_LINES):
            if not stream.readline():
                raise ValueError("APS preamble ended before the expected header")
        with io.TextIOWrapper(stream, encoding="ascii", newline="") as text:
            reader = csv.reader(text, strict=True)
            header = next(reader, [])
            if (
                len(header) != PREDICTOR_COUNT + 1
                or header[0] != "class"
                or len(set(header)) != len(header)
                or any(not name or name != name.strip() for name in header[1:])
            ):
                raise ValueError("Unexpected APS header")
            features = np.empty((expected_rows, PREDICTOR_COUNT), dtype=np.float64)
            labels = np.empty(expected_rows, dtype=np.int8)
            rows = 0
            missing_cells = 0
            for rows, row in enumerate(reader, start=1):
                if rows > expected_rows or len(row) != len(header) or row[0] not in LABELS:
                    raise ValueError(f"Unexpected APS record shape or label at row {rows}")
                labels[rows - 1] = LABELS[row[0]]
                values = []
                for token in row[1:]:
                    if token == "na":
                        values.append(np.nan)
                        missing_cells += 1
                    elif NUMERIC_TOKEN(token):
                        values.append(float(token))
                    else:
                        raise ValueError(f"Unexpected APS predictor token at row {rows}: {token!r}")
                features[rows - 1] = values
    if rows != expected_rows:
        raise ValueError(f"Expected {expected_rows} APS records, found {rows}")
    if np.isinf(features).any() or int(np.isnan(features).sum()) != missing_cells:
        raise ValueError("APS predictors contain a nonfinite numeric token")
    return (
        pd.DataFrame(features, columns=header[1:]),
        pd.Series(labels, name="class"),
        PREAMBLE_LINES,
    )


def load_training():
    protocol = read_json(PROTOCOL_PATH)
    payload = TRAINING_PATH.read_bytes()
    checksum = hashlib.sha256(payload).hexdigest()
    if checksum != protocol["training_sha256"]:
        raise ValueError("Official training CSV checksum differs from the frozen protocol")
    training, labels, preamble_lines = parse_aps_csv(payload, TRAINING_ROWS)
    if labels.value_counts().to_dict() != {0: 59_000, 1: 1_000}:
        raise ValueError("Official training data must contain 59,000 negative and 1,000 positive records")
    provenance = {
        "path": TRAINING_PATH.relative_to(ROOT).as_posix(),
        "sha256": checksum,
        "bytes": len(payload),
        "preamble_lines": preamble_lines,
        "source": "UCI APS Failure at Scania Trucks, DOI 10.24432/C51S51",
        "expected_sha256_verified": True,
    }
    return training, labels, provenance


def feature_groups(features):
    """Fingerprint identical numeric predictor rows with missing values in the same positions."""
    values = features.to_numpy()
    normalized = features.mask(features == 0, other=0.0)
    fingerprints = pd.util.hash_pandas_object(normalized, index=False).to_numpy()
    codes, _ = pd.factorize(fingerprints, sort=False)
    counts = np.bincount(codes)
    repeated = np.flatnonzero(counts[codes] > 1)
    if repeated.size:
        # Confirm fingerprint matches using the numeric predictors themselves.
        representatives = {}
        for row in repeated:
            group = codes[row]
            first = representatives.setdefault(group, row)
            if not np.array_equal(values[first], values[row], equal_nan=True):
                raise ValueError("Predictor fingerprint collision detected")
    return codes


def partition_summary(labels, fit, validation, groups, expected, max_delta):
    """Check one split against the complete set of its intended parent row IDs."""
    if np.intersect1d(fit, validation).size or not np.array_equal(
        np.sort(np.concatenate([fit, validation])), np.sort(expected)
    ):
        raise ValueError("partitions overlap, omit rows, or repeat row IDs")
    if np.intersect1d(groups[fit], groups[validation]).size:
        raise ValueError("partitions share a predictor fingerprint")
    parent_prevalence = float(labels[expected].mean())
    summary = {}
    for name, ids in (("fit", fit), ("validation", validation)):
        positives = int(labels[ids].sum())
        if not 0 < positives < len(ids):
            raise ValueError(f"{name} has no examples of one class")
        prevalence = positives / len(ids)
        delta = abs(prevalence - parent_prevalence)
        if delta > max_delta:
            raise ValueError(f"{name} positive prevalence delta exceeds protocol")
        summary[name] = {
            "rows": len(ids),
            "positive": positives,
            "negative": len(ids) - positives,
            "positive_prevalence": prevalence,
            "delta_from_parent": delta,
        }
    return summary


def make_splits(labels, groups, protocol):
    labels = np.asarray(labels, dtype=np.int8)
    groups = np.asarray(groups)
    rows = np.arange(len(labels))
    grouped = np.unique(groups).size != len(groups)
    strategy = StratifiedGroupKFold if grouped else StratifiedKFold
    outer_count = round(1 / protocol["validation_fraction"])
    max_delta = protocol["maximum_absolute_positive_prevalence_delta"]
    cv_count = protocol["cv_folds"]

    def folds(parent, count, seed):
        if not grouped:
            return strategy(n_splits=count, shuffle=True, random_state=seed).split(parent, labels[parent])
        group_ids, dense_codes = np.unique(groups[parent], return_inverse=True)
        # Randomize tie order while preserving each group's class histogram.
        relabeled = np.random.default_rng(seed).permutation(len(group_ids))[dense_codes]
        return strategy(n_splits=count).split(parent, labels[parent], relabeled)

    def candidates():
        seed_pairs = protocol["maximum_split_seed_pairs"] if grouped else 1
        for attempt in range(seed_pairs):
            outer_seed = protocol["seed"] + 2 * attempt
            for outer_index, partition in enumerate(folds(rows, outer_count, outer_seed)):
                yield outer_seed, outer_seed + 1, outer_index, partition

    for rejected_count, candidate in enumerate(candidates()):
        outer_seed, cv_seed, outer_index, (fitting, validation) = candidate
        fit = rows[fitting]
        validation = rows[validation]
        try:
            summary = partition_summary(labels, fit, validation, groups, rows, max_delta)
            inside = [(fit[a], fit[b]) for a, b in folds(fit, cv_count, cv_seed)]
            fold_summaries = [
                partition_summary(labels, a, b, groups, fit, max_delta)
                for a, b in inside
            ]
        except ValueError:
            continue
        if not np.array_equal(np.sort(np.concatenate([b for _, b in inside])), np.sort(fit)):
            raise ValueError("CV validation slices do not cover each fitting row once")
        splits = {"fit": fit, "validation": validation}
        for index, (fold_fit, fold_validation) in enumerate(inside):
            splits[f"cv{index}_fit"] = fold_fit
            splits[f"cv{index}_validation"] = fold_validation
        info = {
            "strategy": strategy.__name__,
            "outer_fold_index_zero_based": outer_index,
            "selection": "First enumerated outer fold passing all split checks. For grouped data, retry only the seed pairs permitted by the protocol.",
            "outer_seed": outer_seed,
            "cv_seed": cv_seed,
            "rejected_split_candidates": rejected_count,
            "max_prevalence_delta": max_delta,
            "outer": summary,
            "inner": fold_summaries,
            "checks": {
                "zero_row_overlap": True,
                "zero_fingerprint_overlap": True,
                "each_partition_has_both_classes": True,
                "class_proportion_within_tolerance": True,
                "all_rows_preserved": True,
                "every_fit_row_validated_once_in_cv": True,
            },
        }
        return splits, info
    raise ValueError("No prespecified outer split passes the partition and CV checks")


def audit_missingness(fitting, labels):
    masks = fitting.isna()
    prior = fitting.shape[1]
    rows = masks.sum(axis=1)
    by_label = {}
    for label, code in LABELS.items():
        selected = rows[labels == code]
        by_label[label] = {
            "records": len(selected),
            "records_with_missing": int((selected > 0).sum()),
            "mean_missing_predictor_fraction": float(selected.mean() / prior),
            "median_missing_predictors": float(selected.median()),
        }
    top = masks.mean().nlargest(10)
    return {
        "scope": "Fitting partition only",
        "by_class": by_label,
        "top_features": [
            {
                "feature": feature,
                "all": float(rate),
                "neg": float(masks.loc[labels == 0, feature].mean()),
                "pos": float(masks.loc[labels == 1, feature].mean()),
            }
            for feature, rate in top.items()
        ],
    }


def plot_eda(path, fitting, labels, missingness):
    os.environ.setdefault("MPLCONFIGDIR", str(PRIVATE / "matplotlib"))
    os.environ.setdefault("MPLBACKEND", "Agg")
    from matplotlib import pyplot as plt
    from matplotlib.ticker import PercentFormatter

    colors = {"neg": "#23678c", "pos": "#a43d00"}
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.4), layout="constrained")
    fig.suptitle("APS fitting partition: class imbalance and missing predictors", fontweight="bold")
    axes[0].set_title("Class counts")
    counts = [int((labels == code).sum()) for code in LABELS.values()]
    bars = axes[0].bar(["Other fault", "APS fault"], counts, color=list(colors.values()))
    axes[0].set_yscale("log")
    axes[0].set_ylim(min(counts) / 2, max(counts) * 2)
    axes[0].set_ylabel("Records (log scale)")
    axes[0].bar_label(bars, fmt=lambda n: f"{int(n):,}", padding=3)
    axes[1].set_title("Features with most missing values")
    top = missingness["top_features"][::-1]
    positions = np.arange(len(top))
    for offset, label in ((-0.19, "neg"), (0.19, "pos")):
        axes[1].barh(positions + offset, [row[label] for row in top], height=0.36,
                     label=label, color=colors[label])
    axes[1].set_yticks(positions, [row["feature"] for row in top])
    axes[1].xaxis.set_major_formatter(PercentFormatter(1))
    axes[1].set_xlabel("Fraction within each class")
    axes[1].legend(title="Class")
    axes[2].set_title("Missing predictors per record")
    row_missing = fitting.isna().sum(axis=1)
    for label, code in LABELS.items():
        fractions = row_missing[labels == code].value_counts(normalize=True).sort_index().cumsum()
        axes[2].step(fractions.index, fractions.values, label=label, color=colors[label], where="post")
    axes[2].yaxis.set_major_formatter(PercentFormatter(1))
    axes[2].set_ylabel("Records at or below count")
    axes[2].set_xlabel("Missing predictors")
    axes[2].legend(title="Class")
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    protocol = read_json(PROTOCOL_PATH)
    features, labels, provenance = load_training()
    groups = feature_groups(features)
    splits, split_info = make_splits(labels, groups, protocol)
    fitting = features.iloc[splits["fit"]]
    fitting_labels = labels.iloc[splits["fit"]]
    missingness = audit_missingness(fitting, fitting_labels)
    group_counts = np.bincount(groups)
    group_positives = np.bincount(groups, weights=labels)
    repeated = group_counts > 1
    missing = features.isna()
    audit = {
        "provenance": provenance,
        "features": list(features.columns),
        "official_training": {
            "rows": len(features),
            "predictors": features.shape[1],
            "class_counts": {"neg": int((labels == 0).sum()), "pos": int((labels == 1).sum())},
            "missing_cells": int(missing.sum().sum()),
            "predictors_with_missing": int(missing.any(axis=0).sum()),
            "records_with_missing": int(missing.any(axis=1).sum()),
            "entirely_missing_predictors": int(missing.all(axis=0).sum()),
            "duplicate_predictor_groups": int(repeated.sum()),
            "rows_in_duplicate_predictor_groups": int(group_counts[repeated].sum()),
            "duplicate_groups_with_conflicting_labels": int(
                ((group_positives > 0) & (group_positives < group_counts)).sum()
            ),
            "rows_dropped": 0,
        },
        "fit_partition_missingness": missingness,
        "split": split_info,
        "limits": [
            "Operational counters and histogram bins have anonymized semantics.",
            "The source lacks a documented truck identifier or prediction-time ordering.",
            "Differences in missingness by class do not identify the missing-data mechanism.",
        ],
    }
    PRIVATE.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(SPLITS_PATH, **splits)
    split_info["manifest_sha256"] = sha256(SPLITS_PATH)
    plot_eda(ARTIFACTS / "eda.png", fitting, fitting_labels, missingness)
    write_json(ARTIFACTS / "audit.json", audit)
    print(f"Verified {len(features):,} official training rows and {features.shape[1]} predictors.")
    print(f"{int(repeated.sum())} duplicate predictor groups. {split_info['strategy']} split checks passed.")
    print(f"Fitting rows: {len(fitting):,}. Validation rows: {len(splits['validation']):,}.")


if __name__ == "__main__":
    main()
