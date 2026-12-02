"""Загрузка и валидация конфигурации из окружения / .env."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[1]
load_dotenv(dotenv_path=PROJECT_ROOT / ".env")

AI_MODES = ("local", "openai")
MODE_ALIASES = {
    "chatgpt": "openai",
    "gpt": "openai",
}

# GPT-6.1 Terra — баланс точности и цены; дешевле — gpt-6-luna.
DEFAULT_OPENAI_MODEL = "gpt-6.1-terra"
DEFAULT_EMBEDDING_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"


@dataclass(frozen=True)
class Config:
    telegram_token: str
    ai_mode: str
    openai_api_key: str = ""
    openai_model: str = DEFAULT_OPENAI_MODEL
    model_name: str = DEFAULT_EMBEDDING_MODEL
    similarity_threshold: float = 0.45
    use_neural: bool = False
    timezone: str = "Europe/Moscow"
    data_dir: Path = PROJECT_ROOT / "data"
    admin_ids: frozenset[int] = field(default_factory=frozenset)

    @property
    def tz(self) -> ZoneInfo:
        return ZoneInfo(self.timezone)

    def available_modes(self) -> list[str]:
        modes = ["local"]
        if self.openai_api_key:
            modes.append("openai")
        return modes

    def model_for(self, mode: str) -> str:
        return {
            "openai": self.openai_model,
        }.get(mode, self.model_name if self.use_neural else "fuzzy")


def parse_bool(value: str, name: str = "value") -> bool:
    normalized = value.strip().lower()
    if normalized in {"1", "true", "yes", "y", "on"}:
        return True
    if normalized in {"0", "false", "no", "n", "off", ""}:
        return False
    raise RuntimeError(f"{name} должен быть 0 или 1 (или true/false).")


def normalize_mode(value: str) -> str:
    normalized = value.strip().lower()
    return MODE_ALIASES.get(normalized, normalized)


def _resolve_ai_mode(raw: str, openai_key: str) -> str:
    mode = normalize_mode(raw or "auto")
    if mode == "auto":
        if openai_key:
            return "openai"
        return "local"
    if mode not in AI_MODES:
        raise RuntimeError("AI_MODE должен быть одним из: auto, local, openai.")
    if mode == "openai" and not openai_key:
        raise RuntimeError("AI_MODE=openai требует OPENAI_API_KEY.")
    return mode


def _parse_admin_ids(raw: str) -> frozenset[int]:
    ids = set()
    for chunk in raw.replace(";", ",").split(","):
        chunk = chunk.strip()
        if not chunk:
            continue
        try:
            ids.add(int(chunk))
        except ValueError:
            raise RuntimeError("ADMIN_IDS должен быть списком числовых Telegram ID через запятую.") from None
    return frozenset(ids)


def load_config() -> Config:
    token = os.getenv("TELEGRAM_BOT_TOKEN", "").strip()
    if not token:
        raise RuntimeError("Не указан TELEGRAM_BOT_TOKEN. Добавьте его в окружение или .env файл.")

    openai_key = os.getenv("OPENAI_API_KEY", "").strip()

    threshold_raw = os.getenv("SIMILARITY_THRESHOLD", "0.45").strip()
    try:
        threshold = float(threshold_raw)
    except ValueError:
        raise RuntimeError("SIMILARITY_THRESHOLD должен быть числом от 0 до 1.") from None
    if not 0.0 <= threshold <= 1.0:
        raise RuntimeError("SIMILARITY_THRESHOLD должен быть между 0 и 1.")

    timezone = os.getenv("TIMEZONE", "Europe/Moscow").strip() or "Europe/Moscow"
    try:
        ZoneInfo(timezone)
    except (ZoneInfoNotFoundError, ValueError):
        raise RuntimeError(f"Неизвестный часовой пояс TIMEZONE={timezone!r}.") from None

    data_dir = Path(os.getenv("DATA_DIR", "").strip() or PROJECT_ROOT / "data")

    return Config(
        telegram_token=token,
        ai_mode=_resolve_ai_mode(os.getenv("AI_MODE", "auto"), openai_key),
        openai_api_key=openai_key,
        openai_model=os.getenv("OPENAI_MODEL", "").strip() or DEFAULT_OPENAI_MODEL,
        model_name=os.getenv("MODEL_NAME", "").strip() or DEFAULT_EMBEDDING_MODEL,
        similarity_threshold=threshold,
        use_neural=parse_bool(os.getenv("USE_NEURAL", "0"), "USE_NEURAL"),
        timezone=timezone,
        data_dir=data_dir,
        admin_ids=_parse_admin_ids(os.getenv("ADMIN_IDS", "")),
    )
