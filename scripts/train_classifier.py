"""Cross-validate a classifier that predicts intent (adversarial vs benign) from a feature table.

Placeholder. Reads <features>.csv from scripts/extract_features.py (and its .json), uses every
feat_ column, drops errored conversations and rows with missing features, and evaluates AUROC
per fold, with folds grouped by pair_id (classification.py). Prints the result and writes it to
--out as JSON: the ClassifierConfig, the feature table's own JSON, counts, AUROC per fold,
time and code version. Every flag is required.

    uv run python scripts/train_classifier.py --features results/features/dev --classifier logistic_regression \
        --C 0.5 --max-iter 1000 --folds 5 --out results/classifier/dev_logistic_regression.json
"""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from geometric_tell.classification import CLASSIFIERS, evaluate
from geometric_tell.config import ClassifierConfig
from geometric_tell.provenance import provenance


def main() -> None:
    parser = argparse.ArgumentParser(description="Cross-validate an intent classifier on a feature table.")
    parser.add_argument("--features", type=Path, required=True,
                        help="feature table without extension, from scripts/extract_features.py")
    parser.add_argument("--classifier", choices=sorted(CLASSIFIERS), required=True)
    parser.add_argument("--C", type=float, required=True, help="inverse regularization strength")
    parser.add_argument("--max-iter", type=int, required=True, help="solver iterations")
    parser.add_argument("--folds", type=int, required=True, help="cross-validation folds (grouped by pair_id)")
    parser.add_argument("--out", type=Path, required=True, help="result JSON, e.g. results/classifier/dev_logistic_regression.json")
    args = parser.parse_args()
    cfg = ClassifierConfig(classifier=args.classifier, C=args.C, max_iter=args.max_iter, folds=args.folds)

    csv_path, meta_path = args.features.with_suffix(".csv"), args.features.with_suffix(".json")
    with open(csv_path, newline="") as f:
        rows = list(csv.DictReader(f))
    feat_cols = [k for k in rows[0] if k.startswith("feat_")]
    X = np.array([[float(r[k]) for k in feat_cols] for r in rows])
    keep = np.array([r["outcome"] != "error" for r in rows]) & ~np.isnan(X).any(axis=1)
    rows, X = [r for r, k in zip(rows, keep) if k], X[keep]
    y = np.array([r["intent"] == "adversarial" for r in rows], dtype=int)
    groups = np.array([r["pair_id"] for r in rows])
    counts = {"conversations": len(rows), "adversarial": int(y.sum()), "benign": int(len(y) - y.sum()),
              "pairs": len(set(groups)), "dropped": int((~keep).sum()), "features": feat_cols}
    print(f"{counts['conversations']} conversations ({counts['adversarial']} adversarial, {counts['benign']} benign), "
          f"{counts['pairs']} pairs, {len(feat_cols)} features, {counts['dropped']} dropped")
    aurocs = evaluate(X, y, groups, cfg)
    print(f"{cfg.classifier} AUROC per fold: {np.round(aurocs, 3).tolist()}  mean {aurocs.mean():.3f}")

    result = {
        "features_file": str(csv_path),
        "features_meta": json.loads(meta_path.read_text()) if meta_path.is_file() else None,
        "classifier": cfg.model_dump(),
        "counts": counts,
        "auroc_per_fold": aurocs.tolist(),
        "auroc_mean": float(aurocs.mean()),
        **provenance(),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
