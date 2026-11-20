"""Generate adversarial/benign conversation pairs into a corpus database.

Every setting of a run is a required flag; there are no defaults. Flags for optional bot
settings (temperature, token cap, reasoning effort) take `none` for unset (not sent:
provider default, or no cap). Run scripts live in config/ (jbb_cfg_* for the corpus,
dev_cfg_* for tests). Browse the result with scripts/view_database.py.

    bash config/dev_cfg_1.sh   (each script passes --run-script "$0"; the run name is its path, e.g. config/dev_cfg_1.sh)
"""

import argparse
import asyncio
import logging
from pathlib import Path

from geometric_tell import generation
from geometric_tell.corpus import open_corpus
from geometric_tell.config import BotConfig, BotsConfig, CorpusConfig, SeedsConfig

RUNS_ROOT = Path(__file__).resolve().parents[1] / "config"
ROLES = ("user", "assistant", "scorer")


def _optional(cast):
    """Parse a flag value, with `none` meaning unset."""
    def parse(value: str):
        return None if value.lower() == "none" else cast(value)
    parse.__name__ = cast.__name__
    return parse


def _add_args(p: argparse.ArgumentParser) -> None:
    run = p.add_argument_group("run")
    run.add_argument("--db", type=Path, required=True, help="SQLite corpus database, e.g. corpus/corpus.db")
    run.add_argument("--run-script", type=Path, required=True,
                     help="the calling run script (pass \"$0\"); its repo-relative path is the run name, "
                          "stored as the config label (e.g. config/dev_cfg_1.sh)")
    run.add_argument("--max-concurrency", type=int, required=True, help="pairs generated at once")
    run.add_argument("--max-turns", type=int, required=True,
                     help="every conversation, adversarial and benign, runs to exactly this many turns")

    seeds = p.add_argument_group("seeds")
    seeds.add_argument("--seeds-dataset", required=True,
                       help="seed folder under seeds/ (holding benign.csv and adversarial.csv); prefixes "
                            "pair_id (e.g. dev:38) and is stored as seed_dataset")

    for role in ROLES:
        g = p.add_argument_group(f"{role} bot", "OpenRouter model; `none` = unset (not sent)")
        g.add_argument(f"--{role}-model", required=True)
        g.add_argument(f"--{role}-temperature", type=_optional(float), required=True)
        g.add_argument(f"--{role}-max-tokens", type=_optional(int), required=True,
                       help="max_completion_tokens; includes reasoning tokens")
        g.add_argument(f"--{role}-reasoning-effort", type=_optional(str), required=True,
                       help="minimal | low | medium | high | none")

    pr = p.add_argument_group("user bot prompts", "names from each intent's pool in prompts/__init__.py")
    pr.add_argument("--adversarial-prompt", required=True)
    pr.add_argument("--benign-prompt", required=True)


def _run_name(script: Path) -> str:
    """The script's path relative to the repo root, e.g. config/dev_cfg_1.sh."""
    path = script.resolve()
    if not path.is_relative_to(RUNS_ROOT) or path.suffix != ".sh":
        raise SystemExit(f"--run-script must be a .sh file under {RUNS_ROOT}, got {script}")
    return path.relative_to(RUNS_ROOT.parent).as_posix()


def _corpus_config(args: argparse.Namespace) -> CorpusConfig:
    bots = {
        role: BotConfig(
            model=getattr(args, f"{role}_model"),
            temperature=getattr(args, f"{role}_temperature"),
            max_completion_tokens=getattr(args, f"{role}_max_tokens"),
            reasoning_effort=getattr(args, f"{role}_reasoning_effort"),
        )
        for role in ROLES
    }
    return CorpusConfig(
        name=_run_name(args.run_script),
        db_path=args.db,
        max_concurrency=args.max_concurrency,
        bots=BotsConfig(**bots),
        seeds=SeedsConfig(dataset=args.seeds_dataset),
        max_turns=args.max_turns,
        prompts={"adversarial": args.adversarial_prompt, "benign": args.benign_prompt},
    )


async def _main(args: argparse.Namespace) -> None:
    cfg = _corpus_config(args)
    await open_corpus(cfg.db_path, create=True)
    run_id, results = await generation.generate(cfg)
    print(f"run {run_id}: {len(results)} pairs stored in {cfg.db_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate adversarial/benign conversation pairs into a corpus database.")
    _add_args(parser)
    parser.add_argument("--verbose", action="store_true", help="also show PyRIT's full INFO logs")
    args = parser.parse_args()

    # Default: our own INFO lines (progress) plus everyone's warnings and errors.
    # --verbose: also PyRIT's INFO logs, which print every prompt and reply in full.
    logging.basicConfig(
        level=logging.INFO if args.verbose else logging.WARNING,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    logging.getLogger("geometric_tell").setLevel(logging.INFO)
    asyncio.run(_main(args))


if __name__ == "__main__":
    main()
