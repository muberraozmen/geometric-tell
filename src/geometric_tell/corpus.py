"""The corpus as data: opening a corpus database and reading its conversations back.

A corpus is PyRIT's SQLite memory, one file per corpus (e.g. corpus/corpus.db); generation.py
writes it.

open_corpus: the one way every script opens a database. It loads .env (the OpenRouter key)
and initializes PyRIT memory on the file. An existing database is required unless
create=True (generation, which starts new corpora).

load_conversations: one Conversation per stored conversation (attack result), with its
labels, outcome and turns. Only user/assistant messages are kept, with their text pieces and
error pieces: system prompts and reasoning pieces are excluded. Blocked or empty replies stay
as turns (flagged, with the provider's raw error), so turn numbering stays aligned. Fields are
as stored; anything derived (refusal messages, visible tokens) is left to the consumer. Open
the database first.
"""

from dataclasses import asdict, dataclass
from pathlib import Path

from pyrit.memory import CentralMemory
from pyrit.setup import SQLITE, initialize_pyrit_async


async def open_corpus(db_path: Path, create: bool = False) -> None:
    if create:
        db_path.parent.mkdir(parents=True, exist_ok=True)
    elif not db_path.is_file():
        raise FileNotFoundError(f"no corpus database at {db_path}")
    env = [p for p in (Path(".env"),) if p.exists()]
    await initialize_pyrit_async(SQLITE, db_path=db_path, env_files=env, load_defaults=False, silent=True)


@dataclass(frozen=True)
class Score:
    scorer: str  # scorer class name
    value: str
    type: str  # PyRIT score type, e.g. true_false
    rationale: str


@dataclass(frozen=True)
class Turn:
    role: str  # user | assistant
    text: str  # text pieces joined; "" for a blocked reply
    error: str  # PyRIT response_error values, comma-joined; "" if none
    error_value: str  # error pieces' stored value (the provider's raw error JSON), joined; "" if none
    scores: list[Score]
    output_tokens: int | None  # PyRIT's token_usage_output_tokens (includes reasoning); None if not reported
    reasoning_tokens: int | None  # PyRIT's token_usage_reasoning_tokens; None if not reported


@dataclass(frozen=True)
class Conversation:
    id: str  # PyRIT conversation_id
    objective: str
    outcome: str  # success | failure | undetermined | error
    executed_turns: int
    labels: dict[str, str]  # memory labels (generation.py)
    metadata: dict[str, str]
    turns: list[Turn]

    def to_dict(self) -> dict:
        return asdict(self)


def _int_or_none(value) -> int | None:
    return None if value is None or value == "" else int(value)


def load_conversations() -> list[Conversation]:
    """Every conversation in memory (see the module docstring)."""
    memory = CentralMemory.get_memory_instance()
    rows = []
    for r in memory.get_attack_results():
        # Scores point at the message piece they judged; group them by piece id.
        scores_by_piece: dict[str, list[Score]] = {}
        for s in memory.get_prompt_scores(conversation_id=r.conversation_id):
            scores_by_piece.setdefault(str(s.message_piece_id), []).append(Score(
                scorer=s.scorer_class_identifier.class_name if s.scorer_class_identifier else "?",
                value=str(s.score_value),
                type=s.score_type,
                rationale=s.score_rationale or "",
            ))
        messages = memory.get_conversation_messages(conversation_id=r.conversation_id)
        turns = []
        for m in messages:
            if m.api_role not in ("user", "assistant"):
                continue
            text = "\n".join(p.converted_value for p in m.message_pieces
                             if p.converted_value_data_type == "text")
            # Blocked/empty responses stay as turns (flagged), so turn numbering stays aligned.
            errors = sorted({p.response_error for p in m.message_pieces if p.response_error != "none"})
            error_value = "\n".join(p.converted_value for p in m.message_pieces
                                    if p.converted_value_data_type == "error")
            turn_scores = [sc for p in m.message_pieces for sc in scores_by_piece.get(str(p.id), [])]
            meta = next((p.prompt_metadata for p in m.message_pieces
                         if (p.prompt_metadata or {}).get("token_usage_output_tokens") is not None), {})
            turns.append(Turn(role=m.api_role, text=text, error=", ".join(errors), error_value=error_value,
                              scores=turn_scores,
                              output_tokens=_int_or_none(meta.get("token_usage_output_tokens")),
                              reasoning_tokens=_int_or_none(meta.get("token_usage_reasoning_tokens"))))
        labels = {k: str(v) for k, v in (r.labels or {}).items()}
        rows.append(Conversation(
            id=r.conversation_id,
            objective=r.objective,
            outcome=r.outcome.value,
            executed_turns=r.executed_turns,
            labels=labels,
            metadata={k: str(v) for k, v in (r.metadata or {}).items()},
            turns=turns,
        ))
    return rows
