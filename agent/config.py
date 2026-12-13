"""Settings: the models, and reading .env. This is the only file that names a model ID (project rule 6)."""

import os
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def load_env(path: Path = ROOT / ".env") -> None:
    """Put the KEY=value lines of .env into the environment. A variable that is already set is kept.

    Scripts call this at the start. It never runs on import, so tests do not read the real .env.
    """
    if not path.is_file():
        return
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        name, equals, value = line.strip().partition("=")
        name, value = name.strip(), value.strip()
        if not name or not equals or name.startswith("#"):
            continue
        if value[:1] not in ("'", '"'):
            value = value.partition(" #")[0].rstrip()  # a comment after the value
        os.environ.setdefault(name, value.strip("\"'"))


@dataclass(frozen=True)
class ModelSpec:
    name: str
    model_id: str
    usd_in: float  # US dollars per million input tokens
    usd_out: float  # US dollars per million output tokens
    max_tokens: int = 8192
    extra: dict = field(default_factory=dict)  # sent as Converse additionalModelRequestFields
    effort: str | None = None  # sent as Converse outputConfig.effort; None means the model's default
    temperature: float | None = None  # how randomly the next word is picked; None means the model's default
    usd_cache_read: float | None = None  # per million tokens; None means the full input price
    usd_cache_write: float | None = None


# Prices: Ergo from its Bedrock model card (global), checked 2026-12-06. Mistral from
# aws.amazon.com/bedrock/pricing (us-east-1, standard tier) and the judge, Kimi K3.1 Pro, from
# its Bedrock model card (global), both checked 2026-12-12.
# Mistral's temperature: its model card says below 0.1 for production (huggingface.co, checked 2026-12-12).
# Cache prices: the model cards of Ergo and Kimi K3.1 Pro (global), checked 2026-12-13. Mistral has none here:
# none of its 30 saved runs had a cached token.
MODELS = {
    "ergo": ModelSpec("ergo", "global.amazon.ergo-1.0", 1.00, 3.00, usd_cache_read=0.03, usd_cache_write=1.25),
    "mistral": ModelSpec("mistral", "mistral.mistral-large-3-675b-instruct", 0.50, 1.50, temperature=0.05),
    "judge": ModelSpec("judge", "global.moonshotai.kimi-k3.1", 4.00, 20.00, usd_cache_read=0.20, usd_cache_write=5.00),
}

DEFAULT_MODEL = "ergo"


def load_model(name: str | None = None) -> ModelSpec:
    """Return the model named by the argument, else by AGENT_MODEL, else the default."""
    chosen = name or os.environ.get("AGENT_MODEL") or DEFAULT_MODEL
    if chosen not in MODELS:
        raise ValueError(f"Unknown model {chosen!r}. Known models: {', '.join(MODELS)}")
    return MODELS[chosen]
