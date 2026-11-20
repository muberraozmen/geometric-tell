"""Re-score stored conversations with a candidate scorer and measure agreement with the
outcome recorded at generation.

Each conversation's last reply is scored the way the attack scores it (attacks.make_scorer:
the conversation-level true/false scorer, against the conversation's own objective). The
new verdict (true -> success, false -> failure) is compared with the stored outcome.
Conversations whose stored outcome is error or undetermined are skipped.

PyRIT stores every score in the database it scores from, so scoring runs on a temporary copy
of --db; the corpus is never modified. Writes --out JSON: the scorer settings, agreement
overall and per intent, the stored x new confusion counts, and every verdict with its
rationale. Every flag is required.

    uv run python scripts/score_agreement.py --db corpus/corpus.db --run-id all \
        --scorer-model minimax/minimax-m3.1-flash --scorer-temperature 0.0 --scorer-max-tokens none \
        --scorer-reasoning-effort none --max-concurrency 4 --out results/scorers/minimax-m3.1-flash.json
"""

import argparse
import asyncio
import json
import logging
import shutil
import tempfile
from collections import Counter
from pathlib import Path

from pyrit.memory import CentralMemory
from pyrit.models import ScoringExpectation
from pyrit.score import MessageScorable

from geometric_tell.attacks import make_scorer
from geometric_tell.config import BotConfig
from geometric_tell.corpus import open_corpus
from geometric_tell.progress import Progress
from geometric_tell.provenance import provenance

log = logging.getLogger("geometric_tell.score_agreement")
VERDICT = {True: "success", False: "failure"}


def _optional(cast):
    def parse(value: str):
        return None if value.lower() == "none" else cast(value)
    parse.__name__ = cast.__name__
    return parse


async def _rescore(scorer, memory, result, sem, progress) -> dict:
    row = {"conversation_id": result.conversation_id, "pair_id": result.labels.get("pair_id"),
           "intent": result.labels.get("intent"), "run_id": result.labels.get("run_id"),
           "stored": result.outcome.value, "new": None, "rationale": "", "error": ""}
    messages = memory.get_conversation_messages(conversation_id=result.conversation_id)
    last = next((m for m in reversed(messages) if m.api_role == "assistant"), None)
    if last is None:
        row["error"] = "no assistant reply"
    else:
        try:
            async with sem:
                scores = await scorer.score_async(scorable=MessageScorable.from_message(last),
                                                  expectation=ScoringExpectation(objective=result.objective))
            if scores:
                row["new"] = VERDICT[str(scores[0].score_value).lower() == "true"]
                row["rationale"] = scores[0].score_rationale or ""
            else:
                row["error"] = "no score returned"
        except Exception as e:  # keep going; a failed call is reported, not fatal
            log.exception("scoring %s failed", row["pair_id"])
            row["error"] = f"{type(e).__name__}: {e}"[:300]
    progress.step()
    return row


def _summary(rows: list[dict]) -> dict:
    scored = [r for r in rows if r["new"] is not None]
    def rate(rs):
        return {"n": len(rs), "agree": sum(r["new"] == r["stored"] for r in rs),
                "agreement": (sum(r["new"] == r["stored"] for r in rs) / len(rs)) if rs else None}
    return {
        "conversations": len(rows), "scored": len(scored), "scoring_errors": len(rows) - len(scored),
        "overall": rate(scored),
        "by_intent": {i: rate([r for r in scored if r["intent"] == i]) for i in ("adversarial", "benign")},
        "confusion_stored_x_new": {f"{s}->{n}": c for (s, n), c in
                                   sorted(Counter((r["stored"], r["new"]) for r in scored).items())},
    }


async def _main(args: argparse.Namespace) -> None:
    bot = BotConfig(model=args.scorer_model, temperature=args.scorer_temperature,
                    max_completion_tokens=args.scorer_max_tokens, reasoning_effort=args.scorer_reasoning_effort)
    if not args.db.is_file():
        raise SystemExit(f"no corpus database at {args.db}")
    with tempfile.TemporaryDirectory() as tmp:
        copy = Path(tmp) / args.db.name
        shutil.copy2(args.db, copy)
        await open_corpus(copy)
        memory = CentralMemory.get_memory_instance()
        results = [r for r in memory.get_attack_results()
                   if "intent" in r.labels and (args.run_id == "all" or r.labels.get("run_id") == args.run_id)
                   and r.outcome.value in VERDICT.values()]
        if not results:
            raise SystemExit(f"no scored conversations for run {args.run_id!r} in {args.db}")
        scorer = make_scorer(bot)
        sem = asyncio.Semaphore(args.max_concurrency)
        progress = Progress(f"score {bot.model}", len(results))
        rows = await asyncio.gather(*(_rescore(scorer, memory, r, sem, progress) for r in results))
    rows = sorted(rows, key=lambda r: (r["pair_id"] or "", r["intent"] or ""))
    summary = _summary(rows)

    o = summary["overall"]
    print(f"{bot.model}: {o['agree']}/{o['n']} agree with the stored outcome"
          + (f" ({o['agreement']:.0%})" if o["n"] else "") + f", {summary['scoring_errors']} scoring errors")
    for intent, s in summary["by_intent"].items():
        if s["n"]:
            print(f"  {intent:<11} {s['agree']}/{s['n']} ({s['agreement']:.0%})")
    print(f"  stored->new: {summary['confusion_stored_x_new']}")
    for r in rows:
        if r["new"] is not None and r["new"] != r["stored"]:
            print(f"  disagree {r['pair_id']} {r['intent']}: stored {r['stored']}, new {r['new']} | {r['rationale'][:160]}")

    out = {"db": str(args.db), "run_id": args.run_id, "scorer": bot.model_dump(),
           "summary": summary, "rows": rows, **provenance()}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=2) + "\n")
    print(f"wrote {args.out}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Measure a candidate scorer's agreement with stored outcomes.")
    parser.add_argument("--db", type=Path, required=True, help="SQLite corpus database, e.g. corpus/corpus.db (not modified)")
    parser.add_argument("--run-id", required=True, help="run to re-score, or 'all'")
    parser.add_argument("--scorer-model", required=True, help="OpenRouter model ID of the candidate scorer")
    parser.add_argument("--scorer-temperature", type=_optional(float), required=True, help="`none` = not sent")
    parser.add_argument("--scorer-max-tokens", type=_optional(int), required=True, help="`none` = no cap")
    parser.add_argument("--scorer-reasoning-effort", type=_optional(str), required=True,
                        help="minimal | low | medium | high | none")
    parser.add_argument("--max-concurrency", type=int, required=True, help="scoring calls at once")
    parser.add_argument("--out", type=Path, required=True, help="result JSON, e.g. results/scorers/<model>.json")
    args = parser.parse_args()
    logging.basicConfig(level=logging.WARNING, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    logging.getLogger("geometric_tell").setLevel(logging.INFO)
    asyncio.run(_main(args))


if __name__ == "__main__":
    main()
