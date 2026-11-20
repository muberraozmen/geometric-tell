"""Embedding storage: one vector per unique text, per embedder, in a sidecar SQLite file.

Each corpus database gets its own embeddings file next to it (corpus/corpus.db ->
corpus/corpus.embeddings.db), since PyRIT's schema check rejects tables it doesn't know.

    geometric_tell_embeddings(embedder, text_sha256, dim, vector)   key (embedder, text_sha256)

vector is float32 bytes. Texts are keyed by their SHA-256, so a text repeated across turns or
conversations (e.g. a fixed refusal) is embedded once, and embedding a grown corpus only
embeds the texts not stored yet. Trajectories are assembled from these at read time
(geometry.py). Functions here take the corpus database path.
"""

import asyncio
import hashlib
import logging
import sqlite3
from pathlib import Path

import numpy as np

from geometric_tell.models import make_embedding_client
from geometric_tell.config import EmbedderConfig
from geometric_tell.progress import Progress

log = logging.getLogger(__name__)

TABLE = "geometric_tell_embeddings"


def text_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def sidecar_path(db_path: Path) -> Path:
    """The embeddings file for a corpus database: corpus/corpus.db -> corpus/corpus.embeddings.db."""
    return db_path.with_suffix(".embeddings.db")


def _connect(db_path: Path) -> sqlite3.Connection:
    con = sqlite3.connect(sidecar_path(db_path))
    con.execute(
        f"CREATE TABLE IF NOT EXISTS {TABLE} ("
        "embedder TEXT NOT NULL, text_sha256 TEXT NOT NULL, dim INTEGER NOT NULL, vector BLOB NOT NULL, "
        "PRIMARY KEY (embedder, text_sha256))"
    )
    return con


def stored_hashes(db_path: Path, embedder: str) -> set[str]:
    with _connect(db_path) as con:
        return {h for (h,) in con.execute(f"SELECT text_sha256 FROM {TABLE} WHERE embedder = ?", (embedder,))}


def store(db_path: Path, embedder: str, vectors: dict[str, np.ndarray], replace: bool = False) -> None:
    """Add vectors keyed by text hash. Hashes already stored for this embedder are kept as they
    are, or overwritten if replace=True."""
    rows = [(embedder, h, len(v), np.asarray(v, dtype=np.float32).tobytes()) for h, v in vectors.items()]
    verb = "INSERT OR REPLACE" if replace else "INSERT OR IGNORE"
    with _connect(db_path) as con:
        con.executemany(f"{verb} INTO {TABLE} VALUES (?, ?, ?, ?)", rows)


def load(db_path: Path, embedder: str) -> dict[str, np.ndarray]:
    """Every vector stored for `embedder`, keyed by text hash ({} if there's no embeddings file yet)."""
    if not sidecar_path(db_path).is_file():
        return {}
    with _connect(db_path) as con:
        rows = con.execute(f"SELECT text_sha256, vector FROM {TABLE} WHERE embedder = ?", (embedder,))
        return {h: np.frombuffer(b, dtype=np.float32) for h, b in rows}


async def get_embeddings(db_path: Path, cfg: EmbedderConfig, texts: list[str], max_concurrency: int,
                         only_missing: bool = True) -> int:
    """Embed the texts (empty ones skipped) with cfg.model, cfg.batch_size per request, and store
    them; returns how many were embedded. only_missing=True embeds only texts not yet stored for
    the model; False re-embeds every text and overwrites its stored vector. Each batch is
    stored as soon as it arrives, so an interrupted run keeps its progress."""
    by_hash = {text_hash(t): t for t in texts if t.strip()}
    stored = stored_hashes(db_path, cfg.model)
    missing = sorted(by_hash.keys() - stored) if only_missing else sorted(by_hash)
    log.info("%d unique texts, %d already embedded with %s, %d to embed%s",
             len(by_hash), len(by_hash.keys() & stored), cfg.model, len(missing),
             "" if only_missing else " (re-embedding all)")
    if not missing:
        return 0
    client = make_embedding_client()
    batches = [missing[i:i + cfg.batch_size] for i in range(0, len(missing), cfg.batch_size)]
    sem = asyncio.Semaphore(max_concurrency)
    progress = Progress(f"embed {cfg.model}", len(batches))

    async def one(batch: list[str]) -> None:
        async with sem:
            response = await client.embeddings.create(model=cfg.model, input=[by_hash[h] for h in batch])
        by_index = {d.index: d.embedding for d in response.data}
        if sorted(by_index) != list(range(len(batch))):
            raise RuntimeError(f"{cfg.model}: asked for {len(batch)} embeddings, got indices {sorted(by_index)}")
        store(db_path, cfg.model, {h: np.array(by_index[i], dtype=np.float32) for i, h in enumerate(batch)},
              replace=not only_missing)
        progress.step()

    await asyncio.gather(*(one(b) for b in batches))
    return len(missing)
