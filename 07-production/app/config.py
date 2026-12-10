"""
Settings for the Nimbus support API, read from environment variables (and .env in development).

💡 WHY a settings class: every value that differs between your laptop, staging and production
(model, database URL, keys, limits) lives in ONE place, with types and defaults, and comes from the
environment. That's the "12-factor app" rule: config in the environment, never in code.
"""

from functools import lru_cache
from pathlib import Path

from dotenv import load_dotenv
from pydantic_settings import BaseSettings, SettingsConfigDict

# Load the repo's .env into the environment (for the Anthropic SDK too). It doesn't override variables that
# are already set, so in Docker (where .env isn't copied into the image) compose's env_file wins.
ENV_FILE = Path(__file__).resolve().parents[2] / ".env"
load_dotenv(ENV_FILE)


class Settings(BaseSettings):
    # 🐍 PYTHON NOTE: pydantic-settings fills each field from the environment variable with the same
    # name (case-insensitive): MODEL=... sets `model`. Types are validated, so RATE_LIMIT_PER_MINUTE=abc fails fast.
    model_config = SettingsConfigDict(extra="ignore")   # values come from the environment (see load_dotenv above)

    # The agent's model (env AGENT_MODEL; separate from the course-wide MODEL on purpose). Haiku, because
    # we MEASURED it: lesson 04's eval scored it as accurate as Sonnet on support questions at 1/16 of the
    # cost, and the project's load test found that Sonnet 5.5 sends its final answer in one burst after a
    # tool call (no visible streaming), while Haiku 5.5 streams it. Re-measure when models change.
    agent_model: str = "claude-haiku-5-5"
    # How hard the model thinks before answering (low / medium / high...; empty = the model's default).
    # Lower effort = answers start sooner and cost less. Check quality with your eval before raising it.
    effort: str | None = "low"
    database_url: str | None = None                  # postgresql://... → Postgres checkpointer; unset → in memory
    # "key:user_id:role,..." where role is customer or staff. A stand-in for a real auth system
    # (OAuth / sessions): enough to show that WHO is calling decides what they may do.
    app_api_keys: str = "demo-key:demo-user:customer,staff-key:staff-1:staff"
    rate_limit_per_minute: int = 10                  # per user
    max_model_calls_per_turn: int = 8                # stops runaway agent loops (Phase 3 lesson 06)
    max_message_chars: int = 2000                    # reject huge inputs before they cost money

    def api_keys(self) -> dict[str, tuple[str, str]]:
        """{api_key: (user_id, role)}"""
        parts = [p.strip().split(":") for p in self.app_api_keys.split(",") if p.count(":") == 2]
        return {key: (user, role) for key, user, role in parts}


@lru_cache   # 🐍 builds the Settings once and reuses it on every call
def get_settings() -> Settings:
    return Settings()
