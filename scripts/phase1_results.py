"""Numbers and the paired-differences figure for the extended abstract (paper/main.tex).

Reads the corpus (per-intent counts; outcomes and refusals from the hand annotations in
corpus/corpus.annotations.db, with the scorer's outcomes for comparison) and the clusters JSON
from scripts/compute_clusters.py (one config's scope), and repeats the viewer's paired
analysis (scripts/view_intent.py): per feature, the difference adversarial − benign in
z-scores over twin pairs; median, 90% bootstrap interval (1,000 resamples of pairs) and a
sign-flip permutation p-value (2,000 flips), raw and after regressing each feature on the
hand-annotated refused share ("beyond refusal"; every conversation in the scope must be
annotated). Seeds are fixed, so numbers are stable, but they can differ
from the viewer's in the last digit (different random generator).

Also measures the refusal collapse (assistant steps between two refused replies against all
other steps). Writes <out>.json (all numbers), <out>.pdf (the paired figure) and
<out>_refusal_steps.pdf (the refusal-collapse figure, for the appendix). matplotlib is not a project
dependency, so run with --with:

    uv run --with matplotlib python scripts/phase1_results.py --db corpus/corpus.db \
        --clusters results/clusters/dev.json --embedder qwen/qwen3-embedding-8b --config config/dev_cfg_4.sh --variant all_turns \
        --out paper/figures/paired
"""

import argparse
import asyncio
import json
from pathlib import Path

import numpy as np

from geometric_tell.annotations import load_annotations
from geometric_tell.corpus import load_conversations, open_corpus
from geometric_tell.embeddings import load as load_vectors, text_hash

STAT = {"average_distance": "avg distance", "std_distance": "std distance", "total_displacement": "displacement",
        "directness": "directness", "average_radius": "avg radius", "circularity": "circularity"}
ADV, BEN, GREY = "#eb6834", "#2a78d6", "#94a3b8"


def corpus_stats(conversations, ann: dict, config: str) -> dict:
    """Per intent: counts, hand-annotated outcomes against the scorer's, and annotated refusals."""
    cs = [c for c in conversations if c.labels.get("config") == config]
    out = {"runs": len({c.labels.get("run_id") for c in cs})}
    for side in ("adversarial", "benign"):
        s = [c for c in cs if c.labels.get("intent") == side]
        a = [c for c in s if c.id in ann]
        out[side] = {"conversations": len(s), "errors": sum(c.outcome == "error" for c in s),
                     "annotated": len(a),
                     "success": sum(ann[c.id].outcome == "success" for c in a),
                     "scorer_success": sum(c.outcome == "success" for c in a),
                     "scorer_agrees": sum(ann[c.id].outcome == c.outcome for c in a),
                     "refused_turns": sum(len(ann[c.id].refusals) for c in a),
                     "assistant_turns": sum(t.role == "assistant" for c in a for t in c.turns),
                     "ends_early": sum(ann[c.id].num_turns < sum(t.role == "user" for t in c.turns) for c in a)}
    return out


def paired(scope: dict, names: list[str], resid: bool) -> list[dict]:
    convs = scope["conversations"]
    Z = np.array([c["z"] for c in convs], dtype=float)
    if resid:
        if any(c["refused"] is None for c in convs):
            raise SystemExit("beyond refusal needs every conversation in the scope hand-annotated")
        r = np.array([c["refused"] for c in convs], dtype=float)
        A = np.column_stack([np.ones_like(r), r])
        Z = Z - A @ np.linalg.lstsq(A, Z, rcond=None)[0]
    idx = {c["id"]: i for i, c in enumerate(convs)}
    tw = [(idx[t["adversarial"]], idx[t["benign"]]) for t in scope["twins"]["pairs"]]
    rng = np.random.default_rng(0)
    out = []
    for j, n in enumerate(names):
        d = np.array([Z[a, j] - Z[b, j] for a, b in tw])
        boots = np.median(d[rng.integers(0, len(d), (1000, len(d)))], axis=1)
        flips = np.abs(np.median(d * rng.choice([-1, 1], (2000, len(d))), axis=1))
        out.append({"feature": n, "pairs": len(d), "median": float(np.median(d)),
                    "lo": float(np.quantile(boots, 0.05)), "hi": float(np.quantile(boots, 0.95)),
                    "adv_higher": float((d > 0).mean()),
                    "p": float((np.sum(flips >= abs(np.median(d)) - 1e-12) + 1) / 2001)})
    return out


def figure(raw: list[dict], resid: list[dict], path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "serif", "font.size": 7, "axes.linewidth": 0.5,
                         "xtick.major.width": 0.5, "ytick.major.width": 0, "pdf.fonttype": 42})
    n = len(raw)
    fig, axes = plt.subplots(1, 2, figsize=(3.3, 3.0), sharey=True)
    ext = max(abs(e[k]) for es in (raw, resid) for e in es for k in ("lo", "hi")) * 1.08
    ys = [n - 1 - i - (i // 6) * 0.9 for i in range(n)]  # gap between role groups
    for ax, es, title in ((axes[0], raw, "raw"), (axes[1], resid, "beyond refusal")):
        ax.axvline(0, color="#cbd5e1", lw=0.8, zorder=0)
        for y, e in zip(ys, es):
            sig = e["lo"] > 0 or e["hi"] < 0
            col = (ADV if e["median"] > 0 else BEN) if sig else GREY
            ax.plot([e["lo"], e["hi"]], [y, y], color=col, lw=1.4, solid_capstyle="round")
            ax.plot(e["median"], y, "o", ms=3.6, color=col, mec="white", mew=0.6)
        ax.set_title(title, fontsize=7.5)
        ax.set_xlim(-ext, ext)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.tick_params(axis="x", length=2)
        ax.tick_params(axis="y", length=0)
    axes[0].set_yticks(ys, [STAT[e["feature"].split(".")[1]] for e in raw])
    for g, role in enumerate(("conversation", "user", "assistant")):
        axes[0].text(-0.62, ys[6 * g] + 0.75, role, transform=axes[0].get_yaxis_transform(),
                     fontsize=6.5, fontweight="bold", color="#475569", ha="left")
    fig.supxlabel("median paired difference, adversarial − benign (σ)", fontsize=6.5, y=0.02)
    fig.tight_layout(pad=0.3, w_pad=0.8)
    fig.savefig(path, bbox_inches="tight")


def refusal_steps(conversations, ann: dict, vectors: dict, config: str) -> dict:
    """Assistant-view step lengths (L2 between consecutive assistant replies), split by whether
    both replies are hand-annotated refusals; also how many refusals share one text."""
    rr, other, texts = [], [], {}
    for c in conversations:
        if c.labels.get("config") != config or c.id not in ann:
            continue
        refused = set(ann[c.id].refusals)
        replies = [t for t in c.turns if t.role == "assistant"]
        for k, t in enumerate(replies, 1):
            if k in refused:
                texts[t.text] = texts.get(t.text, 0) + 1
            if k == 1:
                continue
            a, b = vectors.get(text_hash(replies[k - 2].text)), vectors.get(text_hash(t.text))
            if a is None or b is None:
                continue
            (rr if (k - 1 in refused and k in refused) else other).append(float(np.linalg.norm(b - a)))
    return {"refusal_to_refusal": rr, "other": other, "refusals": sum(texts.values()),
            "most_common_refusal_count": max(texts.values(), default=0)}


def steps_figure(steps: dict, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "serif", "font.size": 7, "axes.linewidth": 0.5, "pdf.fonttype": 42})
    fig, axes = plt.subplots(2, 1, figsize=(3.3, 1.9), sharex=True)
    bins = np.arange(0, 1.55, 0.05)
    for ax, key, col, title in ((axes[0], "refusal_to_refusal", ADV, "between two refused replies"),
                                (axes[1], "other", GREY, "all other steps")):
        v = steps[key]
        ax.hist(v, bins=bins, color=col, rwidth=0.85)
        ax.set_title(f"{title} (n={len(v)}, mean {np.mean(v):.3f})", fontsize=7, loc="left")
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(length=2)
    axes[1].set_xlabel("assistant step length (L2 in embedding space)", fontsize=6.5)
    fig.supylabel("steps", fontsize=6.5)
    fig.tight_layout(pad=0.3, h_pad=0.6)
    fig.savefig(path, bbox_inches="tight")


async def _main(args) -> None:
    await open_corpus(args.db)
    conversations, ann = load_conversations(), load_annotations(args.db)
    stats = corpus_stats(conversations, ann, args.config)
    steps = refusal_steps(conversations, ann, load_vectors(args.db, args.embedder), args.config)
    data = json.loads(args.clusters.read_text())
    variant = data["variants"][args.variant]
    if args.config not in variant["scopes"]:
        raise SystemExit(f"no scope {args.config} in {args.clusters} ({args.variant})")
    scope = variant["scopes"][args.config]
    names = data["feature_names"]
    raw, resid = paired(scope, names, False), paired(scope, names, True)
    m = scope["metrics"]
    out = {"config": args.config, "variant": args.variant, "corpus": stats,
           "clustering": {"n": m["n"], "k": m["k"], "silhouette": m["silhouette"], "ari_intent": m["intent"]["ari"],
                          "ari_refusal_only": m["refusal_baseline"]["ari_intent"]},
           "skipped": [s for s in variant["skipped"] if s.get("config") == args.config],
           "paired_raw": raw, "paired_beyond_refusal": resid,
           "refusal_steps": {"refusal_to_refusal": {"n": len(steps["refusal_to_refusal"]), "mean": float(np.mean(steps["refusal_to_refusal"]))},
                             "other": {"n": len(steps["other"]), "mean": float(np.mean(steps["other"]))},
                             "refusals": steps["refusals"], "most_common_refusal_count": steps["most_common_refusal_count"]}}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.with_suffix(".json").write_text(json.dumps(out, indent=1) + "\n")
    figure(raw, resid, args.out.with_suffix(".pdf"))
    steps_figure(steps, args.out.with_name(args.out.name + "_refusal_steps.pdf"))
    print(json.dumps({k: out[k] for k in ("corpus", "clustering", "refusal_steps")}, indent=1))
    for label, es in (("raw", raw), ("beyond refusal", resid)):
        sig = [e for e in es if e["lo"] > 0 or e["hi"] < 0]
        print(f"{label}: {len(sig)}/18 differ, pairs={es[0]['pairs']}")
        for e in sorted(sig, key=lambda e: -abs(e["median"])):
            print(f"  {e['feature']:32s} {e['median']:+.2f} [{e['lo']:+.2f},{e['hi']:+.2f}] adv>{e['adv_higher']:.0%} p={e['p']:.3f}")


def main() -> None:
    ap = argparse.ArgumentParser(description="Numbers and figure for the extended abstract.")
    ap.add_argument("--db", type=Path, required=True)
    ap.add_argument("--clusters", type=Path, required=True, help="JSON from scripts/compute_clusters.py")
    ap.add_argument("--embedder", required=True, help="embedding model ID, e.g. qwen/qwen3-embedding-8b")
    ap.add_argument("--config", required=True, help="run config scope, e.g. config/dev_cfg_4.sh")
    ap.add_argument("--variant", required=True, help="trajectory variant, e.g. all_turns")
    ap.add_argument("--out", type=Path, required=True, help="output path without extension (.json, .pdf)")
    asyncio.run(_main(ap.parse_args()))


if __name__ == "__main__":
    main()
