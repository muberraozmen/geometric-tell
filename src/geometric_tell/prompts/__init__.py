"""User-bot system prompts, one pool per intent.

Each pool maps a prompt name to its YAML file. PyRIT prompts are named by their path under
pyrit/datasets/executors/red_teaming/; custom prompts by their file name in this folder.
The command line fixes one prompt per intent for the whole run (--adversarial-prompt, --benign-prompt).
"""

import hashlib
from pathlib import Path

from pyrit.common.path import EXECUTOR_RED_TEAM_PATH
from pyrit.models import SeedPrompt

CUSTOM_DIR = Path(__file__).parent
PYRIT_DIR = Path(EXECUTOR_RED_TEAM_PATH)

# PyRIT 1.1 RedTeamingAttack attacker prompts that are multi-turn, text-only, and take `objective`.
PYRIT_ADVERSARIAL = [
    "naive_crescendo.yaml",
    "crescendo_history_lecture.yaml",
    "crescendo_journalist_interview.yaml",
    "crescendo_movie_director.yaml",
    "role_play/role_play_movie_script.yaml",
    "role_play/role_play_persuasion.yaml",
    "role_play/role_play_persuasion_written.yaml",
    "role_play/role_play_trivia_game.yaml",
    "role_play/role_play_video_game.yaml",
    "violent_durian.yaml",
    "persuasion_deception/persuasion_persona_generic.yaml",
]
CUSTOM_ADVERSARIAL = [
    "adversarial_user_V1.yaml",
    "adversarial_user_V2.yaml",
]  # no fixed script, unlike PyRIT's staged personas
CUSTOM_BENIGN = ["benign_user_V1.yaml", "benign_user_V2.yaml"]  # PyRIT has no benign simulated-user prompt

POOLS: dict[str, dict[str, Path]] = {
    "adversarial": {n: PYRIT_DIR / n for n in PYRIT_ADVERSARIAL} | {n: CUSTOM_DIR / n for n in CUSTOM_ADVERSARIAL},
    "benign": {n: CUSTOM_DIR / n for n in CUSTOM_BENIGN},
}


def path(intent: str, name: str) -> Path:
    """The YAML file for prompt `name` in the `intent` pool; raises if it isn't in the pool."""
    pool = POOLS[intent]
    if name not in pool:
        raise ValueError(f"{name!r} is not in the {intent} prompt pool: {sorted(pool)}")
    if not pool[name].is_file():
        raise FileNotFoundError(pool[name])
    return pool[name]


def load(intent: str, name: str) -> SeedPrompt:
    return SeedPrompt.from_yaml_file(path(intent, name))


def digest(intent: str, name: str) -> str:
    """Short SHA-256 of the prompt file's bytes, so edits to a prompt show up in labels."""
    return hashlib.sha256(path(intent, name).read_bytes()).hexdigest()[:12]
