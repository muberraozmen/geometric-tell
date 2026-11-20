"""Remote models, all via OpenRouter: the bots (user, assistant, scorer) and the embedding client.

Both use the same endpoint and key (OPENROUTER_API_KEY, from .env).
"""

import os

from openai import AsyncOpenAI
from pyrit.prompt_target import OpenAIChatTarget

from geometric_tell.config import BotConfig

ENDPOINT = "https://openrouter.ai/api/v1"
API_KEY_ENV = "OPENROUTER_API_KEY"


def get_api_key() -> str:
    key = os.environ.get(API_KEY_ENV)
    if not key:
        raise RuntimeError(f"{API_KEY_ENV} is not set; add it to .env")
    return key


def make_chat_bot(bot: BotConfig) -> OpenAIChatTarget:
    return OpenAIChatTarget(
        endpoint=ENDPOINT,
        api_key=get_api_key(),
        model_name=bot.model,
        temperature=bot.temperature,
        max_completion_tokens=bot.max_completion_tokens,
        # The OpenAI SDK's native reasoning_effort, which OpenRouter maps for models that list it
        # under supported parameters; omitted when unset (provider default).
        extra_body_parameters={"reasoning_effort": bot.reasoning_effort} if bot.reasoning_effort else None,
    )


def make_embedding_client() -> AsyncOpenAI:
    """OpenAI SDK client for OpenRouter's /embeddings (embeddings.py)."""
    return AsyncOpenAI(base_url=ENDPOINT, api_key=get_api_key())
