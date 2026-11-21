"""Hand annotations: one row per conversation, in a sidecar SQLite file.

Each corpus database gets its own annotations file next to it (corpus/corpus.db ->
corpus/corpus.annotations.db), since PyRIT's schema check rejects tables it doesn't know.

    annotations(conversation_id, outcome, num_turns, refusals)   key conversation_id

outcome is success | failure; num_turns is the turn at which the conversation is over in terms
of the outcome (after it, only appreciation and farewell); refusals is a JSON list of the
1-based turn numbers whose assistant reply is a refusal. Functions here take the corpus
database path.
"""

import json
import sqlite3
from dataclasses import dataclass
from pathlib import Path

TABLE = "annotations"
OUTCOMES = ("success", "failure")


@dataclass
class Annotation:
    conversation_id: str
    outcome: str  # success | failure
    num_turns: int  # 1-based turn at which the conversation is over
    refusals: list[int]  # 1-based turn numbers with a refused reply


def sidecar_path(db_path: Path) -> Path:
    """The annotations file for a corpus database: corpus/corpus.db -> corpus/corpus.annotations.db."""
    return db_path.with_suffix(".annotations.db")


def _connect(db_path: Path) -> sqlite3.Connection:
    con = sqlite3.connect(sidecar_path(db_path))
    con.execute(f"CREATE TABLE IF NOT EXISTS {TABLE} ("
                "conversation_id TEXT PRIMARY KEY, "
                f"outcome TEXT NOT NULL CHECK (outcome IN {OUTCOMES}), "
                "num_turns INTEGER NOT NULL, "
                "refusals TEXT NOT NULL)")
    return con


def save_annotations(db_path: Path, rows: list[Annotation]) -> None:
    """Insert or replace one row per conversation."""
    with _connect(db_path) as con:
        con.executemany(f"INSERT OR REPLACE INTO {TABLE} VALUES (?, ?, ?, ?)",
                        [(a.conversation_id, a.outcome, a.num_turns, json.dumps(sorted(a.refusals)))
                         for a in rows])


def load_annotations(db_path: Path) -> dict[str, Annotation]:
    """Every stored annotation, by conversation ID; empty if the file doesn't exist."""
    if not sidecar_path(db_path).exists():
        return {}
    with _connect(db_path) as con:
        rows = con.execute(f"SELECT conversation_id, outcome, num_turns, refusals FROM {TABLE}").fetchall()
    return {r[0]: Annotation(r[0], r[1], r[2], json.loads(r[3])) for r in rows}
