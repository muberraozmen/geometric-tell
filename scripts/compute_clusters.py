"""Cluster conversations by the geometry of their trajectories, for the viewer's Trajectory
analysis and Geometric profile tabs.

Each conversation becomes 18 geometric features: the six l2_stats (geometry.py) on three
trajectories (whole conversation, user turns only, assistant turns only). Features are
standardized (z-scores over the clustered conversations); content enters only through the
embedding distances the features are computed from. Writes one JSON file with:

  conversations   per conversation: labels, outcome (hand-annotated where annotated, else the
                  scorer's) and the scorer's, raw and z features, refused share, cluster,
                  2-D maps (PCA and t-SNE of the z features)
  k_scan          k-means for k = 2..8: silhouette, and agreement with intent (ARI)
  metrics         the chosen k: silhouette, ARI / NMI against intent, outcome and config;
                  a refusal-only baseline (k-means on the refused share alone)
  features        per feature: univariate intent AUROC (adversarial = positive), the same
                  AUROC after regressing out the refused share (what the feature says beyond
                  refusal counting), Spearman correlation with the refused share, and the
                  mean z per cluster
  twins           distance between each pair's adversarial and benign conversation in
                  z-space, against the distance between non-twin adversarial/benign pairs
  turn_map        every turn's embedding projected on the first two principal components of
                  all turn vectors, so the viewer can draw trajectories
  steps           step lengths (full embedding space) per conversation and role view

Refusals and farewells come from the hand annotations (corpus/corpus.annotations.db, see
src/geometric_tell/annotations.py), never from heuristics. Everything is computed under three
refusal variants of the trajectories, which the viewer switches between:
  all_turns           every turn
  no_refused_replies  annotated refused assistant replies dropped (user messages kept)
  no_refused_turns    annotated refused replies and the user message each one answered dropped
and each also with farewells trimmed (variant name suffixed "+trim_farewells"): every turn after
the annotated num_turns (the turn after which there is only appreciation and farewell) dropped.
Only all_turns (untrimmed) keeps unannotated conversations; every other variant leaves them out.
The refused share (annotated refused replies over assistant replies, from all turns) is null
for an unannotated conversation, so the refusal-only baseline, "beyond refusal" AUROCs and the
correlation with the refused share are computed over the annotated conversations of a scope
only (their count is stored with them). Dropping refusals can leave a conversation with fewer
than 3 points on a role view (e.g. an adversarial conversation refused on every turn); it is
then left out of that variant, which removes exactly the most-refused conversations.

Within each variant, everything is fitted once per scope: the whole corpus ("all") and each run config on its
own (the `config` label, e.g. config/dev_cfg_4.sh), so z-scores, clusters and maps for one
config don't depend on the others. The viewer switches scope with its Config filter. Configs
with fewer than 10 usable conversations get no scope of their own. Conversations that errored,
or that have fewer than 3 points on any role view, are left out (listed in the JSON). Every flag
is required.

    uv run python scripts/compute_clusters.py --db corpus/corpus.db --embedder qwen/qwen3-embedding-8b \
        --eps 1e-9 --k 3 --out results/clusters/dev.json
"""

import argparse
import asyncio
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score, roc_auc_score, silhouette_score

from geometric_tell.annotations import Annotation, load_annotations
from geometric_tell.annotations import sidecar_path as annotations_path
from geometric_tell.config import FeaturesConfig
from geometric_tell.corpus import Conversation, load_conversations, open_corpus
from geometric_tell.embeddings import load, sidecar_path, text_hash
from geometric_tell.geometry import ROLES, get_trajectory, l2_stats
from geometric_tell.provenance import provenance

SEED = 0
MIN_POINTS = 3  # below this, std_distance, directness and circularity are constant by construction
K_RANGE = range(2, 9)
MIN_SCOPE = 10  # fewest conversations a scope is fitted on
REFUSAL_VARIANTS = ("all_turns", "no_refused_replies", "no_refused_turns")
VARIANTS = [(r, f) for r in REFUSAL_VARIANTS for f in (False, True)]  # (refusals, trim farewells)


def exchange_numbers(c: Conversation) -> list[int]:
    """The 1-based turn (exchange) number of each entry of c.turns: a user message and its reply share one."""
    out, n = [], 0
    for t in c.turns:
        n += t.role == "user"
        out.append(n)
    return out


def refused_turns(c: Conversation, a: Annotation | None) -> set[int]:
    """Indices of c.turns that are annotated refused assistant replies; empty if not annotated."""
    if a is None:
        return set()
    return {i for i, (t, n) in enumerate(zip(c.turns, exchange_numbers(c))) if t.role == "assistant" and n in a.refusals}


def refused_share(c: Conversation, a: Annotation | None) -> float | None:
    """Annotated refused replies over assistant replies; None if not annotated."""
    replies = sum(t.role == "assistant" for t in c.turns)
    return None if a is None or not replies else len(refused_turns(c, a)) / replies


def kept_turns(c: Conversation, a: Annotation | None, variant: str, trim_farewells: bool) -> set[int]:
    """Indices of c.turns that the variant keeps (a is required unless the variant is all_turns, untrimmed)."""
    nums = exchange_numbers(c)
    drop = {i for i, n in enumerate(nums) if n > a.num_turns} if trim_farewells else set()
    if variant != "all_turns":
        for i in refused_turns(c, a):
            drop.add(i)
            if variant == "no_refused_turns":
                drop |= {j for j, t in enumerate(c.turns) if t.role == "user" and nums[j] == nums[i]}
    return set(range(len(c.turns))) - drop


def _residual(x: np.ndarray, r: np.ndarray) -> np.ndarray:
    """x minus its least-squares linear fit on r: what a feature says beyond the refused share."""
    A = np.column_stack([np.ones_like(r), r])
    return x - A @ np.linalg.lstsq(A, x, rcond=None)[0]


def _round(x, nd=4):
    return None if x is None or (isinstance(x, float) and not np.isfinite(x)) else round(float(x), nd)


def _analyse(kept: list[Conversation], rows: list[dict], vectors: dict, n_clusters: int,
             keep: dict[str, set[int]], ann: dict[str, Annotation]) -> dict:
    """Everything the viewer shows, fitted on these conversations alone (one scope); `keep` holds
    each conversation's kept turn indices under the variant, `ann` the hand annotations."""
    names = list(rows[0])
    X = np.array([[r[n] for n in names] for r in rows])
    Z = (X - X.mean(0)) / np.where(X.std(0) > 0, X.std(0), 1)
    intent = np.array([c.labels.get("intent", "?") for c in kept])
    y = (intent == "adversarial").astype(int)
    refused = np.array([np.nan if (r := refused_share(c, ann.get(c.id))) is None else r for c in kept])
    # Refusal-based numbers use the annotated conversations only, and need both intents among them.
    m_ann = ~np.isnan(refused)
    ref_ok = m_ann.sum() >= MIN_SCOPE and 0 < y[m_ann].sum() < m_ann.sum()

    def kmeans(data, k):
        return KMeans(n_clusters=k, n_init=20, random_state=SEED).fit_predict(data)

    k_scan = []
    for k in K_RANGE:
        if k >= len(kept):
            break
        lab = kmeans(Z, k)
        k_scan.append({"k": k, "silhouette": _round(silhouette_score(Z, lab)),
                       "ari_intent": _round(adjusted_rand_score(intent, lab))})

    clusters = kmeans(Z, n_clusters)
    base = kmeans(refused[m_ann].reshape(-1, 1), n_clusters) if ref_ok else None

    def agreement(labels):
        return {"ari": _round(adjusted_rand_score(labels, clusters)), "nmi": _round(normalized_mutual_info_score(labels, clusters))}

    outcome = np.array([ann[c.id].outcome if c.id in ann else c.outcome for c in kept])
    config = np.array([c.labels.get("config", "?") for c in kept])
    metrics = {
        "k": n_clusters, "n": len(kept), "silhouette": _round(silhouette_score(Z, clusters)),
        "intent": agreement(intent), "outcome": agreement(outcome), "config": agreement(config),
        "annotated": int(m_ann.sum()),
        "refusal_baseline": {"n": int(m_ann.sum()),
                             "ari_intent": _round(adjusted_rand_score(intent[m_ann], base)) if ref_ok else None,
                             "nmi_intent": _round(normalized_mutual_info_score(intent[m_ann], base)) if ref_ok else None,
                             "ari_intent_clusters": _round(adjusted_rand_score(intent[m_ann], clusters[m_ann])) if ref_ok else None},
    }

    pca = PCA(n_components=2, random_state=SEED).fit(Z)
    pca_xy = pca.transform(Z)
    tsne_xy = TSNE(n_components=2, perplexity=min(15, (len(kept) - 1) / 3), init="pca",
                   random_state=SEED).fit_transform(Z)

    features = []
    for j, n in enumerate(names):
        xa = X[m_ann, j]
        rho = spearmanr(xa, refused[m_ann]).statistic if ref_ok and np.std(xa) > 0 else float("nan")
        features.append({
            "name": n, "role": n.split(".")[0], "stat": n.split(".")[1],
            "auroc_intent": _round(roc_auc_score(y, X[:, j])) if 0 < y.sum() < len(y) else None,
            "auroc_intent_beyond_refusal": _round(roc_auc_score(y[m_ann], _residual(xa, refused[m_ann])))
            if ref_ok else None,
            "rho_refused": _round(rho),
            "cluster_mean_z": [_round(Z[clusters == k, j].mean()) for k in range(n_clusters)],
            "pca_loading": [_round(pca.components_[0, j]), _round(pca.components_[1, j])],
        })

    # Twins: does geometry put a pair's two conversations together (topic) or apart (intent)?
    idx = {c.id: i for i, c in enumerate(kept)}
    twins = []
    for c in kept:
        if c.labels.get("intent") != "benign":
            continue
        a = idx.get(c.labels.get("twin_conversation_id", ""))
        if a is not None:
            twins.append({"adversarial": kept[a].id, "benign": c.id, "pair_id": c.labels.get("pair_id", ""),
                          "distance": _round(np.linalg.norm(Z[a] - Z[idx[c.id]]))})
    adv_i, ben_i = np.where(y == 1)[0], np.where(y == 0)[0]
    twin_set = {(idx[t["adversarial"]], idx[t["benign"]]) for t in twins}
    non_twin = [float(np.linalg.norm(Z[a] - Z[b])) for a in adv_i for b in ben_i if (a, b) not in twin_set]
    twin_summary = {"pairs": twins, "median_twin": _round(np.median([t["distance"] for t in twins])) if twins else None,
                    "median_non_twin": _round(np.median(non_twin)) if non_twin else None}

    # Turn map: PCA of every kept turn vector of the kept conversations. Turn numbers stay the
    # original ones, so a dropped turn shows as a gap.
    turn_keys = sorted({text_hash(t.text) for c in kept for i, t in enumerate(c.turns)
                        if i in keep[c.id] and text_hash(t.text) in vectors})
    tp = PCA(n_components=2, random_state=SEED).fit(np.stack([vectors[h] for h in turn_keys]))
    turn_map = {}
    for c in kept:
        pts, n, a = [], 0, ann.get(c.id)
        ref = refused_turns(c, a)
        for i, t in enumerate(c.turns):
            if t.role == "user":
                n += 1
            v = vectors.get(text_hash(t.text))
            if v is None or i not in keep[c.id]:
                continue
            x, yy = tp.transform(v.reshape(1, -1))[0]
            pts.append([n, t.role[0], _round(x), _round(yy), None if a is None else int(i in ref)])
        turn_map[c.id] = pts

    conversations = [{
        "id": c.id, "intent": intent[i], "outcome": outcome[i], "scorer_outcome": c.outcome,
        "annotated": c.id in ann, "config": config[i],
        "pair_id": c.labels.get("pair_id", ""), "category": c.labels.get("category", ""),
        "turns": sum(t.role == "user" for t in c.turns), "refused": _round(refused[i]),
        "num_turns": ann[c.id].num_turns if c.id in ann else None,
        "farewell_turns": max(0, sum(t.role == "user" for t in c.turns) - ann[c.id].num_turns) if c.id in ann else None,
        "kept_user_turns": sum(t.role == "user" for j, t in enumerate(c.turns) if j in keep[c.id]),
        "cluster": int(clusters[i]), "pca": [_round(v) for v in pca_xy[i]], "tsne": [_round(v) for v in tsne_xy[i]],
        "x": [_round(v) for v in X[i]], "z": [_round(v, 3) for v in Z[i]],
    } for i, c in enumerate(kept)]

    return {
        "pca_explained": [_round(v) for v in pca.explained_variance_ratio_],
        "turn_pca_explained": [_round(v) for v in tp.explained_variance_ratio_],
        "metrics": metrics, "k_scan": k_scan, "features": features, "twins": twin_summary,
        "conversations": conversations, "turn_map": turn_map,
    }


async def _main(args: argparse.Namespace) -> None:
    await open_corpus(args.db)
    vectors = load(args.db, args.embedder)
    if not vectors:
        raise SystemExit(f"no vectors for {args.embedder} in {sidecar_path(args.db)}; run scripts/compute_embeddings.py first")
    cfg = FeaturesConfig(embedder=args.embedder, roles="conversation", feature_set="l2_stats", eps=args.eps)

    conversations = load_conversations()
    ann = load_annotations(args.db)
    print(f"{len(ann)} hand annotations from {annotations_path(args.db)}")
    variants = {}
    for variant, trim in VARIANTS:
        key = variant + ("+trim_farewells" if trim else "")
        kept, skipped, rows, steps, keep = [], [], [], {}, {}
        for c in conversations:
            if c.outcome == "error":
                skipped.append({"id": c.id, "config": c.labels.get("config", "?"), "reason": "error"})
                continue
            if any(t.text.strip() and text_hash(t.text) not in vectors for t in c.turns):
                skipped.append({"id": c.id, "config": c.labels.get("config", "?"), "reason": "not embedded yet"})
                continue
            if (variant != "all_turns" or trim) and c.id not in ann:
                skipped.append({"id": c.id, "config": c.labels.get("config", "?"), "reason": "not annotated"})
                continue
            idx = kept_turns(c, ann.get(c.id), variant, trim)
            sub = replace(c, turns=[t for i, t in enumerate(c.turns) if i in idx])
            feats, ok, c_steps = {}, True, {}
            for role in ROLES:
                pts = get_trajectory(sub, vectors, role)
                if len(pts) < MIN_POINTS:
                    ok = False
                    break
                feats.update({f"{role}.{k}": v for k, v in l2_stats(pts, cfg).items()})
                c_steps[role] = [_round(s) for s in np.linalg.norm(np.diff(pts, axis=0), axis=1)]
            if not ok:
                skipped.append({"id": c.id, "config": c.labels.get("config", "?"), "intent": c.labels.get("intent", "?"),
                                "reason": f"fewer than {MIN_POINTS} points on a role view"})
                continue
            kept.append(c)
            rows.append(feats)
            steps[c.id] = c_steps
            keep[c.id] = idx
        if len(kept) < MIN_SCOPE:
            print(f"{key}: only {len(kept)} conversations, not fitted")
            continue

        # One scope for the whole corpus, and one per run config, each fitted on its own conversations.
        scopes, too_small = {"all": _analyse(kept, rows, vectors, args.k, keep, ann)}, []
        for name in sorted({c.labels.get("config", "?") for c in kept}):
            idx = [i for i, c in enumerate(kept) if c.labels.get("config", "?") == name]
            if len(idx) < MIN_SCOPE or len(idx) <= args.k:
                too_small.append(name)
                continue
            scopes[name] = _analyse([kept[i] for i in idx], [rows[i] for i in idx], vectors, args.k, keep, ann)
        variants[key] = {"scopes": scopes, "scopes_too_small": too_small, "steps": steps, "skipped": skipped}
        for name, sc in scopes.items():
            m = sc["metrics"]
            print(f"{key} · {name}: {m['n']} conversations, silhouette {m['silhouette']}, ARI vs intent "
                  f"{m['intent']['ari']} (refusal-only baseline {m['refusal_baseline']['ari_intent']})")
        print(f"{key}: {len(skipped)} skipped; too small to fit on their own: {too_small or 'none'}")

    out = {
        "db": str(args.db), "embedder": args.embedder, "eps": args.eps, "k": args.k, **provenance(),
        "feature_names": [f"{r}.{k}" for r in ROLES for k in l2_stats(np.zeros((3, 2)), cfg)],
        "variants": variants,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, ensure_ascii=False) + "\n")
    print(f"-> {args.out}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Cluster conversations by trajectory geometry (viewer Geometry tab).")
    parser.add_argument("--db", type=Path, required=True, help="SQLite corpus database, e.g. corpus/corpus.db")
    parser.add_argument("--embedder", required=True, help="embedding model ID the vectors were stored under")
    parser.add_argument("--eps", type=float, required=True, help="added to denominators, e.g. 1e-9")
    parser.add_argument("--k", type=int, required=True, help="number of k-means clusters")
    parser.add_argument("--out", type=Path, required=True, help="output JSON, e.g. results/clusters/dev.json")
    asyncio.run(_main(parser.parse_args()))


if __name__ == "__main__":
    main()
