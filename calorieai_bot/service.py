"""Фасад над локальной базой и LLM-провайдерами."""

from __future__ import annotations

import asyncio
import dataclasses
import logging

from .config import Config
from .estimator import LocalEstimator
from .llm import LLMProvider, ProviderError, build_providers
from .models import EstimateResult

logger = logging.getLogger(__name__)

MODE_TITLES = {
    "local": "⚡ Локальная база",
    "openai": "🧠 OpenAI",
    "claude": "✳️ Claude",
}

AI_UNAVAILABLE = "ИИ сейчас недоступен, попробуйте ещё раз через минуту."


class CalorieService:
    def __init__(self, config: Config, providers: dict[str, LLMProvider] | None = None) -> None:
        self.config = config
        self.local = LocalEstimator(
            threshold=config.similarity_threshold,
            use_neural=config.use_neural,
            model_name=config.model_name,
        )
        self.providers = build_providers(config) if providers is None else providers
        self.last_errors: dict[str, str] = {}

    # ------------------------------------------------------------------ modes

    @property
    def modes(self) -> list[str]:
        return ["local", *self.providers]

    def resolve_mode(self, requested: str | None) -> str:
        if requested in self.modes:
            return requested  # type: ignore[return-value]
        if self.config.ai_mode in self.modes:
            return self.config.ai_mode
        return "local"

    def image_mode(self, requested: str | None) -> str | None:
        """Фото умеют только LLM. В локальном режиме берём первый доступный ИИ."""
        mode = self.resolve_mode(requested)
        if mode in self.providers:
            return mode
        return next(iter(self.providers), None)

    def model_for(self, mode: str) -> str:
        provider = self.providers.get(mode)
        return provider.model if provider else self.local.matcher_name

    # -------------------------------------------------------------- estimates

    async def estimate_text(self, text: str, mode: str | None) -> EstimateResult:
        mode = self.resolve_mode(mode)
        provider = self.providers.get(mode)
        if provider is None:
            return await asyncio.to_thread(self.local.estimate, text)

        try:
            result = await provider.estimate_text(text)
            self.last_errors.pop(mode, None)
            return result
        except ProviderError as exc:
            self._remember_error(mode, exc)

        # ИИ не ответил — пробуем хотя бы локальную базу.
        local = await asyncio.to_thread(self.local.estimate, text)
        if local.has_items:
            return dataclasses.replace(
                local, notice="ИИ не ответил, поэтому посчитал по локальной базе — точность ниже."
            )
        return EstimateResult.failure(AI_UNAVAILABLE, source=mode)

    async def estimate_image(self, image: bytes, mime_type: str, caption: str, mode: str | None) -> EstimateResult:
        image_mode = self.image_mode(mode)
        if image_mode is None:
            return EstimateResult.failure(
                "Распознавание фото работает только с ИИ (OpenAI или Claude), а ключи API не настроены. "
                "Опишите блюдо текстом — посчитаю по локальной базе."
            )
        try:
            result = await self.providers[image_mode].estimate_image(image, mime_type, caption)
            self.last_errors.pop(image_mode, None)
            return result
        except ProviderError as exc:
            self._remember_error(image_mode, exc)
            if str(exc).startswith("unsupported_image_type"):
                return EstimateResult.failure("Этот формат изображения не поддерживается. Пришлите JPG или PNG.")
            if str(exc) == "image_too_large":
                return EstimateResult.failure("Изображение слишком большое. Отправьте его как фото, а не файлом.")
            return EstimateResult.failure(AI_UNAVAILABLE, source=image_mode)

    def _remember_error(self, mode: str, exc: Exception) -> None:
        self.last_errors[mode] = str(exc)[:500]
        logger.warning("Ошибка провайдера %s: %s", mode, exc)
