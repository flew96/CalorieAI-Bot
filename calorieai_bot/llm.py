"""Оценка калорий через LLM-провайдеров (OpenAI и Claude).

Оба провайдера используют структурированный вывод (JSON Schema), поэтому
ответ модели всегда парсится в один и тот же формат.
"""

from __future__ import annotations

import base64
import json
import logging
from typing import Any, Protocol

from .models import EstimateResult, FoodEntry

logger = logging.getLogger(__name__)

REQUEST_TIMEOUT_SECONDS = 60.0
SUPPORTED_IMAGE_TYPES = {"image/jpeg", "image/png", "image/gif", "image/webp"}
MAX_IMAGE_BYTES = 5 * 1024 * 1024

_NULLABLE_NUMBER = {"anyOf": [{"type": "number"}, {"type": "null"}]}
_NULLABLE_STRING = {"anyOf": [{"type": "string"}, {"type": "null"}]}

CALORIE_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "items": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "name": {"type": "string"},
                    "amount": _NULLABLE_STRING,
                    "calories": {"type": "number"},
                    "protein_g": _NULLABLE_NUMBER,
                    "fat_g": _NULLABLE_NUMBER,
                    "carbs_g": _NULLABLE_NUMBER,
                },
                "required": ["name", "amount", "calories", "protein_g", "fat_g", "carbs_g"],
                "additionalProperties": False,
            },
        },
        "unclear": {"type": "array", "items": {"type": "string"}},
        "assumptions": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["items", "unclear", "assumptions"],
    "additionalProperties": False,
}

SYSTEM_PROMPT = """\
Ты — нутрициолог в Telegram-боте для подсчёта калорий. Пользователь описывает, что съел \
(текстом или фото), а ты оцениваешь калорийность и БЖУ каждой позиции.

Правила:
- Названия продуктов и все пояснения пиши по-русски, коротко.
- name — название блюда/продукта без количества, например «пицца маргарита».
- amount — количество в удобном виде: «250 г», «2 куска», «330 мл», «1 порция». \
Если количество вообще невозможно оценить — null.
- calories — калории для всего указанного количества этой позиции.
- protein_g, fat_g, carbs_g — граммы белков, жиров и углеводов для всего количества.
- Используй вес, объём, число штук и марку из запроса, если они указаны. \
Иначе бери реалистичную порцию и запиши это в assumptions.
- На фото учитывай видимый размер порции, тарелку, соусы, масло и напитки в кадре. \
Если на упаковке видна пищевая ценность — используй её.
- unclear — то, что не удалось распознать как еду или оценить; это не позиции items.
- Если в сообщении вообще нет еды или напитков, верни пустой items и объясни в unclear.
- assumptions — до 3 коротких допущений, которые сильнее всего влияют на итог.\
"""


def build_text_prompt(text: str) -> str:
    return f"Что я съел:\n{text.strip()}"


def build_image_prompt(caption: str = "") -> str:
    caption = (caption or "").strip()
    prompt = "Оцени калорийность и БЖУ еды на фото. Если блюд несколько — перечисли каждое отдельно."
    if caption:
        prompt += f"\nКомментарий пользователя: {caption}"
    return prompt


class ProviderError(RuntimeError):
    """Ошибка при обращении к LLM. Текст — для логов/диагностики, не для пользователя."""


class LLMProvider(Protocol):
    mode: str
    model: str

    async def estimate_text(self, text: str) -> EstimateResult: ...

    async def estimate_image(self, image: bytes, mime_type: str, caption: str = "") -> EstimateResult: ...


def _to_float(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return float(value)
    try:
        return float(str(value).replace(",", ".").strip())
    except ValueError:
        return None


def _clean_strings(values: Any, limit: int = 5) -> list[str]:
    if not isinstance(values, list):
        return []
    cleaned = [str(v).strip() for v in values if str(v).strip()]
    return cleaned[:limit]


def parse_payload(payload: dict[str, Any], source: str, model: str) -> EstimateResult:
    items: list[FoodEntry] = []
    for raw in payload.get("items") or []:
        if not isinstance(raw, dict):
            continue
        name = str(raw.get("name") or "").strip()
        calories = _to_float(raw.get("calories"))
        if not name or calories is None or calories < 0:
            continue
        amount = raw.get("amount")
        items.append(
            FoodEntry(
                name=name,
                calories=calories,
                amount=str(amount).strip() if amount else None,
                protein=_to_float(raw.get("protein_g")),
                fat=_to_float(raw.get("fat_g")),
                carbs=_to_float(raw.get("carbs_g")),
            )
        )

    unclear = _clean_strings(payload.get("unclear"))
    assumptions = _clean_strings(payload.get("assumptions"), limit=3)

    if not items:
        return EstimateResult(
            source=source,
            model=model,
            unclear=unclear,
            error="Не нашёл в сообщении еду. Опишите, что съели, например: «тарелка борща и 2 куска хлеба».",
        )
    return EstimateResult(items=items, unclear=unclear, assumptions=assumptions, source=source, model=model)


def parse_json_text(raw: str) -> dict[str, Any]:
    raw = (raw or "").strip()
    if not raw:
        raise ProviderError("empty_response")
    try:
        payload = json.loads(raw)
    except json.JSONDecodeError:
        # На всякий случай вырезаем JSON-объект из текста.
        start, end = raw.find("{"), raw.rfind("}")
        if start == -1 or end <= start:
            raise ProviderError(f"invalid_json: {raw[:200]}") from None
        try:
            payload = json.loads(raw[start : end + 1])
        except json.JSONDecodeError:
            raise ProviderError(f"invalid_json: {raw[:200]}") from None
    if not isinstance(payload, dict):
        raise ProviderError("invalid_json: not an object")
    return payload


def _check_image(image: bytes, mime_type: str) -> str:
    mime_type = (mime_type or "image/jpeg").lower()
    if mime_type == "image/jpg":
        mime_type = "image/jpeg"
    if mime_type not in SUPPORTED_IMAGE_TYPES:
        raise ProviderError(f"unsupported_image_type: {mime_type}")
    if len(image) > MAX_IMAGE_BYTES:
        raise ProviderError("image_too_large")
    return mime_type


# --------------------------------------------------------------------------- #
# OpenAI
# --------------------------------------------------------------------------- #


class OpenAIProvider:
    mode = "openai"

    def __init__(self, api_key: str, model: str) -> None:
        from openai import AsyncOpenAI

        self.client = AsyncOpenAI(api_key=api_key, timeout=REQUEST_TIMEOUT_SECONDS, max_retries=2)
        self.model = model
        # Reasoning-модели (gpt-5*, o*) принимают reasoning.effort; low — быстро и дёшево.
        self._use_reasoning = model.startswith(("gpt-5", "o"))

    async def _request(self, content: Any) -> EstimateResult:
        import openai

        kwargs: dict[str, Any] = {
            "model": self.model,
            "instructions": SYSTEM_PROMPT,
            "input": [{"role": "user", "content": content}],
            "max_output_tokens": 4000,
            "text": {
                "format": {
                    "type": "json_schema",
                    "name": "calorie_estimate",
                    "schema": CALORIE_SCHEMA,
                    "strict": True,
                }
            },
        }
        if self._use_reasoning:
            kwargs["reasoning"] = {"effort": "low"}

        try:
            response = await self.client.responses.create(**kwargs)
        except openai.BadRequestError as exc:
            if "reasoning" in str(exc).lower() and "reasoning" in kwargs:
                # Модель не поддерживает reasoning — повторяем без него.
                self._use_reasoning = False
                kwargs.pop("reasoning")
                response = await self.client.responses.create(**kwargs)
            else:
                raise ProviderError(f"bad_request: {exc}") from exc
        except openai.APIError as exc:
            raise ProviderError(f"{type(exc).__name__}: {exc}") from exc

        if getattr(response, "status", None) == "incomplete":
            reason = getattr(getattr(response, "incomplete_details", None), "reason", "unknown")
            raise ProviderError(f"incomplete_response: {reason}")

        return parse_payload(parse_json_text(response.output_text), self.mode, self.model)

    async def estimate_text(self, text: str) -> EstimateResult:
        return await self._request([{"type": "input_text", "text": build_text_prompt(text)}])

    async def estimate_image(self, image: bytes, mime_type: str, caption: str = "") -> EstimateResult:
        mime_type = _check_image(image, mime_type)
        data_url = f"data:{mime_type};base64,{base64.b64encode(image).decode('ascii')}"
        return await self._request(
            [
                {"type": "input_image", "image_url": data_url, "detail": "high"},
                {"type": "input_text", "text": build_image_prompt(caption)},
            ]
        )


# --------------------------------------------------------------------------- #
# Claude (Anthropic)
# --------------------------------------------------------------------------- #

# Модели, для которых доступен серверный fallback при отказе (stop_reason=refusal).
_CLAUDE_FALLBACK_MODELS = {
    "claude-opus-5-5",
    "claude-opus-5",
    "claude-sonnet-5-5",
    "claude-fable-5-1",
    "claude-fable-5-2",
}
_CLAUDE_FALLBACK_BETA = "server-side-fallback-2026-07-01"


class ClaudeProvider:
    mode = "claude"

    def __init__(self, api_key: str, model: str) -> None:
        from anthropic import AsyncAnthropic

        self.client = AsyncAnthropic(api_key=api_key, timeout=REQUEST_TIMEOUT_SECONDS, max_retries=2)
        self.model = model

    def _supports_effort(self) -> bool:
        # effort есть у всех актуальных моделей; нет у Haiku 4.5 / Sonnet 4.5 и старше.
        return not any(tag in self.model for tag in ("-4-5", "-4-1", "-4-0", "-3-"))

    async def _request(self, content: list[dict[str, Any]]) -> EstimateResult:
        import anthropic

        output_config: dict[str, Any] = {"format": {"type": "json_schema", "schema": CALORIE_SCHEMA}}
        if self._supports_effort():
            # Подсчёт калорий не требует глубоких рассуждений — low даёт быстрый ответ.
            output_config["effort"] = "low"

        kwargs: dict[str, Any] = {
            "model": self.model,
            "max_tokens": 8000,
            "system": SYSTEM_PROMPT,
            "messages": [{"role": "user", "content": content}],
            "output_config": output_config,
        }

        try:
            if self.model in _CLAUDE_FALLBACK_MODELS:
                response = await self.client.beta.messages.create(
                    betas=[_CLAUDE_FALLBACK_BETA], fallbacks="default", **kwargs
                )
            else:
                response = await self.client.messages.create(**kwargs)
        except anthropic.APIStatusError as exc:
            raise ProviderError(f"{type(exc).__name__} ({exc.status_code}): {exc.message}") from exc
        except anthropic.APIConnectionError as exc:
            raise ProviderError(f"{type(exc).__name__}: {exc}") from exc

        if response.stop_reason == "refusal":
            raise ProviderError("refusal")
        if response.stop_reason == "max_tokens":
            raise ProviderError("max_tokens")

        text = "".join(block.text for block in response.content if block.type == "text")
        return parse_payload(parse_json_text(text), self.mode, response.model or self.model)

    async def estimate_text(self, text: str) -> EstimateResult:
        return await self._request([{"type": "text", "text": build_text_prompt(text)}])

    async def estimate_image(self, image: bytes, mime_type: str, caption: str = "") -> EstimateResult:
        mime_type = _check_image(image, mime_type)
        return await self._request(
            [
                {
                    "type": "image",
                    "source": {
                        "type": "base64",
                        "media_type": mime_type,
                        "data": base64.standard_b64encode(image).decode("ascii"),
                    },
                },
                {"type": "text", "text": build_image_prompt(caption)},
            ]
        )


def build_providers(config: Any) -> dict[str, LLMProvider]:
    providers: dict[str, LLMProvider] = {}
    if config.openai_api_key:
        try:
            providers["openai"] = OpenAIProvider(config.openai_api_key, config.openai_model)
        except Exception as exc:  # pragma: no cover - зависит от окружения
            logger.error("Не удалось инициализировать OpenAI: %s", exc)
    if config.anthropic_api_key:
        try:
            providers["claude"] = ClaudeProvider(config.anthropic_api_key, config.anthropic_model)
        except Exception as exc:  # pragma: no cover - зависит от окружения
            logger.error("Не удалось инициализировать Claude: %s", exc)
    return providers
