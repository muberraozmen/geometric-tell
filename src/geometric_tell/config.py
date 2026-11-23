"""All configs, built from the command line by the scripts in scripts/.

CorpusConfig (and its parts): corpus generation (generate_corpus.py).
EmbedderConfig: the embedding model (compute_embeddings.py).
FeaturesConfig: trajectories and features (extract_features.py).
ClassifierConfig: the classifier and its evaluation (train_classifier.py).
"""

from pathlib import Path
from typing import Literal

from pydantic import BaseModel, field_validator

from geometric_tell import prompts

class BotConfig(BaseModel):
    model: str | None = None
    temperature: float | None = None  # None: not sent, provider default (some models reject it)
    max_completion_tokens: int | None = None  # includes reasoning tokens; None: no cap
    reasoning_effort: Literal["minimal", "low", "medium", "high"] | None = None  # None: provider default

    @field_validator("model")
    @classmethod
    def _model_set(cls, v: str | None) -> str:
        if not v:
            raise ValueError("model is not set; pass an OpenRouter model ID")
        return v


class BotsConfig(BaseModel):
    user: BotConfig
    assistant: BotConfig
    scorer: BotConfig


SEEDS_ROOT = Path("data/seeds")


class SeedsConfig(BaseModel):
    dataset: str  # seed folder name under data/seeds/; prefixes pair_id and is stored as seed_dataset

    @property
    def dir(self) -> Path:
        """data/seeds/<dataset>, which must contain benign.csv and adversarial.csv."""
        return SEEDS_ROOT / self.dataset


class CorpusConfig(BaseModel):
    name: str  # run name (run script path, e.g. config/dev_cfg_1.sh), stored as the config label
    db_path: Path
    max_concurrency: int
    bots: BotsConfig
    seeds: SeedsConfig
    max_turns: int  # every conversation, adversarial and benign, runs to exactly this many turns
    prompts: dict[str, str]  # user bot's system prompt per intent, fixed for the run; names from
    # each intent's pool in prompts/__init__.py

    @field_validator("prompts")
    @classmethod
    def _prompts_in_pools(cls, v: dict[str, str]) -> dict[str, str]:
        if v.keys() != prompts.POOLS.keys():
            raise ValueError(f"prompts needs exactly these intents: {sorted(prompts.POOLS)}, got {sorted(v)}")
        for intent, name in v.items():
            prompts.path(intent, name)
        return v


class EmbedderConfig(BaseModel):
    model: str  # OpenRouter embedding model ID; also the embedder's name in the embeddings table
    batch_size: int  # texts per embeddings request


class FeaturesConfig(BaseModel):
    embedder: str  # embedding model ID the vectors were stored under
    roles: Literal["conversation", "user", "assistant"]  # which turns form the trajectory
    feature_set: str  # a key of geometry.FEATURE_SETS
    eps: float  # added to denominators (directness, circularity) for numerical stability


class ClassifierConfig(BaseModel):
    classifier: str  # a key of classification.CLASSIFIERS
    C: float  # inverse regularization strength
    max_iter: int  # solver iterations
    folds: int  # cross-validation folds, grouped by pair_id
