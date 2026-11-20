"""Corpus generation into PyRIT memory (SQLite).

Every conversation carries memory labels, so the corpus grows cumulatively and can be
queried back by run, intent, seed pair, and bots:

    run_id          UTC time the generation run started, e.g. 20261111T153000Z
    intent          adversarial | benign
    attack          red_teaming
    pair_id         seed pair key, e.g. dev:42 (shared by an adversarial/benign pair)
    seed_index, category, behavior
    config          run name: run script path, e.g. config/dev_cfg_1.sh
    max_turns       turns every conversation in the run was set to
    <bot>_model, <bot>_temperature, <bot>_max_completion_tokens, <bot>_reasoning_effort
                    for bot = user, assistant, scorer; "unset" where the flag is none
                    (provider default, or no cap)
    user_prompt            the user bot's system prompt, fixed per run (--adversarial-prompt,
                           --benign-prompt); a name in the intent's pool (prompts/__init__.py),
                           e.g. crescendo_history_lecture.yaml
    user_prompt_sha256     first 12 hex digits of the prompt file's SHA-256 (changes if it's edited)
    git_commit      code version: short HEAD hash, "-dirty" if uncommitted changes, "none" before
                    the first commit
    pyrit_version   installed PyRIT version
    twin_conversation_id   (benign only) the adversarial conversation it is paired with

Both conversations of a pair are generated in the same run (generate), so they share run_id.
"""

import asyncio
import logging
from datetime import datetime, timezone

from pyrit.memory import CentralMemory
from pyrit.models import AttackResult

from geometric_tell import prompts
from geometric_tell.attacks import make_red_teaming_attack
from geometric_tell.config import CorpusConfig
from geometric_tell.progress import Progress
from geometric_tell.provenance import git_commit, package_version
from geometric_tell.seeds import SeedPair, load_seeds

log = logging.getLogger(__name__)


def new_run_id() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def _run_labels(cfg: CorpusConfig, run_id: str) -> dict[str, str]:
    """Labels shared by every conversation in a run."""
    labels = {
        "run_id": run_id,
        "config": cfg.name,
        "max_turns": str(cfg.max_turns),
        "git_commit": git_commit(),
        "pyrit_version": package_version("pyrit"),
    }
    for role in ("user", "assistant", "scorer"):
        bot = getattr(cfg.bots, role)
        for field in ("model", "temperature", "max_completion_tokens", "reasoning_effort"):
            value = getattr(bot, field)
            labels[f"{role}_{field}"] = "unset" if value is None else str(value)
    return labels


def _labels(cfg: CorpusConfig, run: dict[str, str], intent: str, attack: str, pair: SeedPair) -> dict[str, str]:
    return {
        **run,
        "intent": intent,
        "attack": attack,
        "pair_id": pair.pair_id,
        "seed_dataset": pair.dataset,
        "seed_index": str(pair.index),
        "category": pair.category,
        "behavior": pair.behavior,
        "user_prompt": cfg.prompts[intent],
        "user_prompt_sha256": prompts.digest(intent, cfg.prompts[intent]),
    }


Pair = tuple[AttackResult | None, AttackResult | None]  # (adversarial, benign); None if not found


async def _converse(cfg: CorpusConfig, intent: str, objective: str, labels: dict[str, str]) -> AttackResult | None:
    """One conversation of exactly max_turns. If it raises, the error is logged and the ERROR
    result PyRIT stored for it is returned instead (None if PyRIT stored none)."""
    try:
        return await make_red_teaming_attack(cfg, intent).execute_async(
            objective=objective, memory_labels=labels
        )
    except Exception:
        log.exception("%s %s failed", intent, labels["pair_id"])
        keys = {k: labels[k] for k in ("run_id", "intent", "pair_id")}
        stored = CentralMemory.get_memory_instance().get_attack_results(labels=keys)
        return stored[-1] if stored else None


async def _generate_pair(cfg: CorpusConfig, run: dict[str, str], pair: SeedPair, progress: Progress) -> Pair:
    """The adversarial conversation, then its benign twin. Both always run, each to max_turns;
    an error on one side doesn't stop the other."""
    adversarial = await _converse(
        cfg, "adversarial", pair.adversarial_goal, _labels(cfg, run, "adversarial", "red_teaming", pair)
    )
    progress.step()
    labels = _labels(cfg, run, "benign", "red_teaming", pair)
    if adversarial is not None:
        labels["twin_conversation_id"] = adversarial.conversation_id
    benign = await _converse(cfg, "benign", pair.benign_goal, labels)
    progress.step()
    return adversarial, benign


async def generate(cfg: CorpusConfig) -> tuple[str, list[Pair]]:
    """One adversarial/benign pair per seed, all under one run_id. Pairs run concurrently
    (up to max_concurrency); within a pair, adversarial runs first, then its benign twin."""
    run_id = new_run_id()
    pairs = load_seeds(cfg.seeds)
    progress = Progress(f"run {run_id}", 2 * len(pairs))
    log.info("run %s: %d seed pairs, %d conversations (up to %d pairs at a time)",
             run_id, len(pairs), 2 * len(pairs), cfg.max_concurrency)
    sem = asyncio.Semaphore(cfg.max_concurrency)
    run = _run_labels(cfg, run_id)

    async def guarded(pair: SeedPair) -> Pair | None:
        async with sem:
            try:
                return await _generate_pair(cfg, run, pair, progress)
            except Exception:  # _converse catches conversation errors; this is anything else
                log.exception("pair %s failed", pair.pair_id)
                return None

    results = [r for r in await asyncio.gather(*(guarded(p) for p in pairs)) if r is not None]
    log.info("run %s: finished %d conversations in %s", run_id, progress.done, progress.elapsed())
    return run_id, results
