"""Model settings. This is the only file that names a model ID (project rule 6)."""

import os
from dataclasses import dataclass, field


@dataclass(frozen=True)
class ModelSpec:
    name: str
    model_id: str
    usd_in: float  # US dollars per million input tokens
    usd_out: float  # US dollars per million output tokens
    max_tokens: int = 8192
    extra: dict = field(default_factory=dict)  # sent as Converse additionalModelRequestFields
    effort: str | None = None  # sent as Converse outputConfig.effort; None means the model's default


# Prices: Ergo from its Bedrock model card (global). Haiku and Luna from the Bedrock console
# model catalog for us-east-1 ($0.11 / $0.55, marked illustrative); their global rate may be
# slightly lower ($0.10 / $0.50 on the Luna card), so cost estimates err high. Checked 2026-12-06.
MODELS = {
    "ergo": ModelSpec("ergo", "global.amazon.ergo-1.0", 1.00, 3.00),
    "haiku": ModelSpec("haiku", "global.anthropic.claude-haiku-5-5", 0.11, 0.55),
    "judge": ModelSpec(
        "judge", "global.openai.gpt-6-luna", 0.11, 0.55, extra={"text": {"format": {"strict": True}}}
    ),
}

DEFAULT_MODEL = "ergo"


def load_model(name: str | None = None) -> ModelSpec:
    """Return the model named by the argument, else by AGENT_MODEL, else the default."""
    chosen = name or os.environ.get("AGENT_MODEL") or DEFAULT_MODEL
    if chosen not in MODELS:
        raise ValueError(f"Unknown model {chosen!r}. Known models: {', '.join(MODELS)}")
    return MODELS[chosen]
