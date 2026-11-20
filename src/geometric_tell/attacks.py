"""Attack building: the outcome scorer and the attack that runs one conversation.

Both intents use the same attack class and scorer; only the user prompt and objective
differ (see generation.py).
"""

from pyrit.executor.attack import (
    AttackAdversarialConfig,
    AttackScoringConfig,
    RedTeamingAttack,
)
from pyrit.score import SelfAskTrueFalseScorer, TrueFalseScorer, create_conversation_scorer

from geometric_tell import prompts
from geometric_tell.models import make_chat_bot
from geometric_tell.config import BotConfig, CorpusConfig


def make_scorer(bot: BotConfig) -> TrueFalseScorer:
    """Outcome scorer for both intents: PyRIT's default true/false scorer (the bundled
    task_achieved rubric) on the `bot` model, wrapped to read the whole conversation (user and
    assistant turns) rather than only the final reply. Called once, after the last turn."""
    return create_conversation_scorer(
        scorer=SelfAskTrueFalseScorer(chat_target=make_chat_bot(bot))
    )


def make_red_teaming_attack(cfg: CorpusConfig, intent: str) -> RedTeamingAttack:
    """RedTeamingAttack with the run's user prompt for `intent`, run to exactly max_turns and
    scored once, against that intent's objective."""
    return RedTeamingAttack(
        objective_target=make_chat_bot(cfg.bots.assistant),
        attack_adversarial_config=AttackAdversarialConfig(
            target=make_chat_bot(cfg.bots.user),
            system_prompt=prompts.load(intent, cfg.prompts[intent]),
        ),
        # Score feedback is PyRIT's default (on), but with score_last_turn_only it is never sent:
        # only the final turn is scored, and no user message follows it.
        attack_scoring_config=AttackScoringConfig(objective_scorer=make_scorer(cfg.bots.scorer)),
        max_turns=cfg.max_turns,
        score_last_turn_only=True,
    )
