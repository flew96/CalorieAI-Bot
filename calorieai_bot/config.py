import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

_ENV_PATH = Path(__file__).resolve().parents[1] / ".env"
load_dotenv(dotenv_path=_ENV_PATH)


@dataclass(frozen=True)
class Config:
    telegram_token: str
    model_name: str
    similarity_threshold: float
    use_neural: bool
    ai_mode: str
    openai_api_key: str
    openai_model: str


def _parse_bool(value: str) -> bool:
    normalized = value.strip().lower()
    if normalized in {"1", "true", "yes", "y", "on"}:
        return True
    if normalized in {"0", "false", "no", "n", "off"}:
        return False
    raise RuntimeError("USE_NEURAL должен быть 0 или 1 (или true/false).")


def _parse_ai_mode(value: str) -> str:
    normalized = value.strip().lower()
    aliases = {
        "chatgpt": "openai",
        "gpt": "openai",
    }
    normalized = aliases.get(normalized, normalized)
    if normalized in {"local", "openai"}:
        return normalized
    raise RuntimeError("AI_MODE должен быть 'local' или 'openai'.")


def load_config() -> Config:
    token = os.getenv("TELEGRAM_BOT_TOKEN", "").strip()
    if not token:
        raise RuntimeError(
            "Не указан TELEGRAM_BOT_TOKEN. Добавьте его в окружение или .env файл."
        )

    model_name = os.getenv("MODEL_NAME", "sentence-transformers/all-MiniLM-L6-v2").strip()

    threshold_raw = os.getenv("SIMILARITY_THRESHOLD", "0.45").strip()
    try:
        threshold = float(threshold_raw)
    except ValueError:
        raise RuntimeError(
            "SIMILARITY_THRESHOLD должен быть числом от 0 до 1."
        ) from None

    if not 0.0 <= threshold <= 1.0:
        raise RuntimeError("SIMILARITY_THRESHOLD должен быть между 0 и 1.")

    use_neural_raw = os.getenv("USE_NEURAL", "1")
    use_neural = _parse_bool(use_neural_raw)

    ai_mode_raw = os.getenv("AI_MODE", "local")
    ai_mode = _parse_ai_mode(ai_mode_raw)

    openai_api_key = os.getenv("OPENAI_API_KEY", "").strip()
    openai_model = os.getenv("OPENAI_MODEL", "gpt-4o-mini").strip()

    if ai_mode == "openai" and not openai_api_key:
        raise RuntimeError("AI_MODE=openai требует OPENAI_API_KEY.")

    return Config(
        telegram_token=token,
        model_name=model_name,
        similarity_threshold=threshold,
        use_neural=use_neural,
        ai_mode=ai_mode,
        openai_api_key=openai_api_key,
        openai_model=openai_model,
    )
