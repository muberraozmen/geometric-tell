"""Geometry: a conversation as a trajectory in embedding space, and the shape of that trajectory.

get_trajectory: placeholder. One point per turn, in conversation order, from the stored embedding
of the turn's text (embeddings.py). Turns can be restricted to one role (ROLES). Turns with no
stored vector (empty texts, e.g. blocked replies, aren't embedded) are skipped. Open
(Phase 1 Summary Report, open questions): how blocked replies should appear; their raw error is on Turn.error_value.

FEATURE_SETS: placeholder. Maps a name to a function (trajectory, FeaturesConfig) ->
{feature: value}; a new set is one function plus one entry.

l2_stats: six L2-norm-based statistics of the moves between points. For points v_1..v_N,
step lengths D_i = |v_{i+1} - v_i| and radii R_i = |v_i - mu| around the centroid mu:
    average_distance    mean(D)
    std_distance        std(D)
    total_displacement  |v_N - v_1|
    directness          |v_N - v_1| / (sum(D) + eps)
    average_radius      mean(R)
    circularity         std(R) / (mean(R) + eps)
Undefined (NaN) for trajectories with fewer than 2 points.
"""

from typing import Callable

import numpy as np

from geometric_tell.config import FeaturesConfig
from geometric_tell.corpus import Conversation
from geometric_tell.embeddings import text_hash


ROLES = {"conversation": ("user", "assistant"), "user": ("user",), "assistant": ("assistant",)}


def get_trajectory(conversation: Conversation, vectors: dict[str, np.ndarray], roles: str) -> np.ndarray:
    """(points x dim) array of the conversation's turns of `roles` (a key of ROLES)."""
    keep = ROLES[roles]
    # TODO: find an embedding vector for refusals, and use it for turns whose text is None or
    # empty (e.g. blocked replies, raw error on Turn.error_value). They are skipped for now.
    points = [vectors.get(text_hash(t.text)) for t in conversation.turns if t.role in keep]
    points = [p for p in points if p is not None]
    if not points:
        return np.empty((0, 0), dtype=np.float32)
    return np.stack(points)


def l2_stats(points: np.ndarray, cfg: FeaturesConfig) -> dict[str, float]:
    names = ("average_distance", "std_distance", "total_displacement", "directness",
             "average_radius", "circularity")
    if len(points) < 2:
        return dict.fromkeys(names, float("nan"))
    steps = np.linalg.norm(np.diff(points, axis=0), axis=1)
    radii = np.linalg.norm(points - points.mean(axis=0), axis=1)
    displacement = float(np.linalg.norm(points[-1] - points[0]))
    return {
        "average_distance": float(steps.mean()),
        "std_distance": float(steps.std()),
        "total_displacement": displacement,
        "directness": displacement / (float(steps.sum()) + cfg.eps),
        "average_radius": float(radii.mean()),
        "circularity": float(radii.std()) / (float(radii.mean()) + cfg.eps),
    }


FEATURE_SETS: dict[str, Callable[[np.ndarray, FeaturesConfig], dict[str, float]]] = {"l2_stats": l2_stats}
