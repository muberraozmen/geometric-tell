"""Build trajectories from stored embeddings and write one feature row per conversation.

Writes <out>.csv and <out>.json. The CSV has conversation_id, outcome, n_points, every label,
then the features (prefixed feat_). The JSON records how it was made: the database, the
FeaturesConfig, row count, time and code version. Vectors must already be stored by
scripts/compute_embeddings.py. Every flag is required.

    uv run python scripts/extract_features.py --db corpus/corpus.db --embedder <model id> \
        --roles conversation --feature-set l2_stats --eps 1e-9 --out results/features/dev
"""

import argparse
import asyncio
import csv
import json
from pathlib import Path

from geometric_tell.config import FeaturesConfig
from geometric_tell.corpus import load_conversations, open_corpus
from geometric_tell.embeddings import load, sidecar_path
from geometric_tell.geometry import FEATURE_SETS, ROLES, get_trajectory
from geometric_tell.provenance import provenance


async def _main(args: argparse.Namespace) -> None:
    cfg = FeaturesConfig(embedder=args.embedder, roles=args.roles, feature_set=args.feature_set, eps=args.eps)
    await open_corpus(args.db)
    vectors = load(args.db, cfg.embedder)
    if not vectors:
        raise SystemExit(f"no vectors for {cfg.embedder} in {sidecar_path(args.db)}; run scripts/compute_embeddings.py first")
    rows = []
    for c in load_conversations():
        points = get_trajectory(c, vectors, cfg.roles)
        feats = FEATURE_SETS[cfg.feature_set](points, cfg)
        rows.append({"conversation_id": c.id, "outcome": c.outcome, "n_points": len(points),
                     **c.labels, **{f"feat_{k}": v for k, v in feats.items()}})
    columns = list(dict.fromkeys(k for r in rows for k in r))  # label keys can differ between conversations
    columns = [k for k in columns if not k.startswith("feat_")] + [k for k in columns if k.startswith("feat_")]
    csv_path, meta_path = args.out.with_suffix(".csv"), args.out.with_suffix(".json")
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=columns, restval="")
        writer.writeheader()
        writer.writerows(rows)
    meta = {"db": str(args.db), "features": cfg.model_dump(), "rows": len(rows), **provenance()}
    meta_path.write_text(json.dumps(meta, indent=2) + "\n")
    print(f"wrote {len(rows)} conversations to {csv_path} (+ {meta_path.name})")


def main() -> None:
    parser = argparse.ArgumentParser(description="Write a feature table from a corpus's stored embeddings.")
    parser.add_argument("--db", type=Path, required=True, help="SQLite corpus database, e.g. corpus/corpus.db")
    parser.add_argument("--embedder", required=True, help="embedding model ID the vectors were stored under")
    parser.add_argument("--roles", choices=sorted(ROLES), required=True, help="which turns form the trajectory")
    parser.add_argument("--feature-set", choices=sorted(FEATURE_SETS), required=True)
    parser.add_argument("--eps", type=float, required=True, help="added to denominators, e.g. 1e-9")
    parser.add_argument("--out", type=Path, required=True,
                        help="output path without extension, e.g. results/features/dev (writes .csv and .json)")
    asyncio.run(_main(parser.parse_args()))


if __name__ == "__main__":
    main()
