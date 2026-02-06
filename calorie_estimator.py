import json
import logging
import re
from dataclasses import dataclass
from difflib import SequenceMatcher
from typing import Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)

try:
    from sentence_transformers import SentenceTransformer, util
    import numpy as np

    _SENTENCE_TRANSFORMERS_AVAILABLE = True
except Exception:  # pragma: no cover - fallback if model deps missing
    _SENTENCE_TRANSFORMERS_AVAILABLE = False

try:
    from openai import OpenAI

    _OPENAI_AVAILABLE = True
except Exception:  # pragma: no cover - optional dependency
    _OPENAI_AVAILABLE = False

try:
    from google import genai

    _GEMINI_AVAILABLE = True
except Exception:  # pragma: no cover - optional dependency
    _GEMINI_AVAILABLE = False

try:
    from anthropic import Anthropic

    _ANTHROPIC_AVAILABLE = True
except Exception:  # pragma: no cover - optional dependency
    _ANTHROPIC_AVAILABLE = False


PROTECTED_PHRASES = [
    "mac and cheese",
    "peanut butter and jelly",
    "fish and chips",
    "salt and pepper",
]

UNIT_MAP = {
    "граммы": "g",
    "грамм": "g",
    "г": "g",
    "гр": "g",
    "grams": "g",
    "gram": "g",
    "g": "g",
    "килограммы": "kg",
    "килограмм": "kg",
    "кг": "kg",
    "kilograms": "kg",
    "kilogram": "kg",
    "kg": "kg",
    "ounces": "oz",
    "ounce": "oz",
    "oz": "oz",
    "миллилитры": "ml",
    "миллилитр": "ml",
    "мл": "ml",
    "milliliters": "ml",
    "milliliter": "ml",
    "ml": "ml",
    "литры": "l",
    "литр": "l",
    "л": "l",
    "liters": "l",
    "liter": "l",
    "l": "l",
    "стаканы": "cup",
    "стакан": "cup",
    "чашки": "cup",
    "чашка": "cup",
    "cups": "cup",
    "cup": "cup",
    "столовые ложки": "tbsp",
    "столовая ложка": "tbsp",
    "ст. л": "tbsp",
    "ст л": "tbsp",
    "ст.л": "tbsp",
    "ст.л.": "tbsp",
    "tablespoons": "tbsp",
    "tablespoon": "tbsp",
    "tbsp": "tbsp",
    "чайные ложки": "tsp",
    "чайная ложка": "tsp",
    "ч. л": "tsp",
    "ч л": "tsp",
    "ч.л": "tsp",
    "ч.л.": "tsp",
    "teaspoons": "tsp",
    "teaspoon": "tsp",
    "tsp": "tsp",
    "ломтик": "slice",
    "ломтика": "slice",
    "ломтики": "slice",
    "кусок": "piece",
    "куска": "piece",
    "куски": "piece",
    "slice": "slice",
    "slices": "slice",
    "piece": "piece",
    "pieces": "piece",
    "item": "item",
    "items": "item",
    "serving": "serving",
    "servings": "serving",
    "can": "can",
    "cans": "can",
    "bottle": "bottle",
    "bottles": "bottle",
    "glass": "glass",
    "glasses": "glass",
    "roll": "roll",
    "rolls": "roll",
    "bowl": "bowl",
    "bowls": "bowl",
}

UNIT_WORDS = sorted(UNIT_MAP.keys(), key=len, reverse=True)
ALLOWED_UNITS = sorted(set(UNIT_MAP.values()))

WORD_NUMBERS = {
    "a": 1,
    "an": 1,
    "one": 1,
    "один": 1,
    "одна": 1,
    "одно": 1,
    "two": 2,
    "два": 2,
    "две": 2,
    "three": 3,
    "три": 3,
    "four": 4,
    "четыре": 4,
    "five": 5,
    "пять": 5,
    "six": 6,
    "шесть": 6,
    "seven": 7,
    "семь": 7,
    "eight": 8,
    "восемь": 8,
    "nine": 9,
    "девять": 9,
    "ten": 10,
    "десять": 10,
    "half": 0.5,
    "половина": 0.5,
    "пол": 0.5,
    "quarter": 0.25,
    "четверть": 0.25,
}

STOPWORDS = {
    "of",
    "a",
    "an",
    "the",
    "some",
    "my",
    "your",
    "this",
    "that",
    "for",
    "with",
    "and",
    "to",
    "in",
    "on",
    "и",
    "с",
    "со",
    "без",
    "на",
    "по",
    "к",
    "из",
    "у",
}

RU_TRANSLATIONS = [
    (r"\bкуриная грудка\b", "chicken breast"),
    (r"\bкурица\b", "chicken"),
    (r"\bстейк\b", "steak"),
    (r"\bговядина\b", "beef"),
    (r"\bлосось\b", "salmon"),
    (r"\bяйцо\b|\bяйца\b", "egg"),
    (r"\bбекон\b", "bacon"),
    (r"\bсосиска\b|\bсосиски\b", "sausage"),
    (r"\bпицца\b", "pizza"),
    (r"\bпепперони\b", "pepperoni"),
    (r"\bбургер\b", "burger"),
    (r"\bчизбургер\b", "cheeseburger"),
    (r"\bкартофель фри\b|\bфри\b", "french fries"),
    (r"\bсладкий картофель\b", "sweet potato"),
    (r"\bкартошка\b|\bкартофель\b", "potato"),
    (r"\bрис\b", "rice"),
    (r"\bпаста\b|\bмакароны\b", "pasta"),
    (r"\bовсянка\b", "oatmeal"),
    (r"\bхлеб\b", "bread"),
    (r"\bбагет\b", "bagel"),
    (r"\bсалат\b", "salad"),
    (r"\bмолоко\b", "milk"),
    (r"\bйогурт\b", "yogurt"),
    (r"\bсыр\b", "cheese"),
    (r"\bарахисовая паста\b", "peanut butter"),
    (r"\bоливковое масло\b", "olive oil"),
    (r"\bмасло\b", "butter"),
    (r"\bгазировка\b|\bсода\b", "soda"),
    (r"\bкофе\b", "coffee"),
    (r"\bлатте\b", "latte"),
    (r"\bпиво\b", "beer"),
    (r"\bвино\b", "wine"),
    (r"\bмороженое\b", "ice cream"),
    (r"\bшоколад\b", "chocolate"),
    (r"\bпеченье\b", "cookie"),
    (r"\bблин\b|\bблины\b", "pancake"),
    (r"\bвафля\b|\bвафли\b", "waffle"),
    (r"\bтако\b", "taco"),
    (r"\bбуррито\b", "burrito"),
    (r"\bсуши\b|\bролл\b|\bроллы\b", "sushi roll"),
    (r"\bбатончик\b", "granola bar"),
    (r"\bминдаль\b", "almonds"),
    (r"\bяблок(о|а|и)\b", "apple"),
    (r"\bбанан(ы|)\b", "banana"),
    (r"\bапельсин(ы|)\b", "orange"),
    (r"\bвиноград\b", "grapes"),
    (r"\bклубник(а|и)\b", "strawberries"),
    (r"\bчерник(а|и)\b|\bголубик(а|и)\b", "blueberries"),
    (r"\bавокадо\b", "avocado"),
]


@dataclass(frozen=True)
class FoodItem:
    id: str
    name: str
    aliases: List[str]
    unit_calories: Dict[str, float]
    serving_description: str
    calories_per_100g: Optional[float] = None
    calories_per_100ml: Optional[float] = None

    def all_names(self) -> List[str]:
        return [self.name] + self.aliases


@dataclass(frozen=True)
class EstimateResult:
    total_calories: float
    lines: List[str]
    unclear: List[str]
    error_message: Optional[str] = None
    warning: Optional[str] = None

    @property
    def has_matches(self) -> bool:
        return bool(self.lines)


@dataclass(frozen=True)
class ParsedItem:
    item_id: str
    quantity: Optional[float]
    unit: Optional[str]
    raw: str


@dataclass(frozen=True)
class ParsedOutput:
    items: List[ParsedItem]
    unclear: List[str]


def build_system_prompt(items: List[FoodItem]) -> str:
    allowed_lines = "\n".join(f"- {item.id}: {item.name}" for item in items)
    units = ", ".join(ALLOWED_UNITS)
    return (
        "Ты парсер еды. Верни только JSON без пояснений.\n"
        "Формат: {\"items\":[{\"id\":\"...\",\"quantity\":2,\"unit\":\"slice\"}],"
        "\"unclear\":[\"...\"]}.\n"
        "Если количество не указано — ставь 1. Если единица не указана — null.\n"
        "Допустимые id продуктов (выбирай только из списка):\n"
        f"{allowed_lines}\n"
        f"Допустимые единицы: {units}.\n"
        "Если не уверен в продукте, добавь его в unclear."
    )


class BaseMatcher:
    def match(self, text: str) -> Tuple[FoodItem, float]:
        raise NotImplementedError


class NeuralMatcher(BaseMatcher):
    def __init__(self, items: List[FoodItem], model_name: str) -> None:
        self.items = items
        self.model = SentenceTransformer(model_name)
        self.texts = ["; ".join(item.all_names()) for item in items]
        self.embeddings = self.model.encode(
            self.texts, normalize_embeddings=True, show_progress_bar=False
        )

    def match(self, text: str) -> Tuple[FoodItem, float]:
        query = self.model.encode([text], normalize_embeddings=True)
        scores = util.cos_sim(query, self.embeddings)[0].cpu().numpy()
        best_idx = int(np.argmax(scores))
        best_score = float(scores[best_idx])
        return self.items[best_idx], best_score


class FallbackMatcher(BaseMatcher):
    def __init__(self, items: List[FoodItem]) -> None:
        self.items = items
        self.texts = [self._normalize(" ".join(item.all_names())) for item in items]

    def match(self, text: str) -> Tuple[FoodItem, float]:
        target = self._normalize(text)
        best_idx = 0
        best_score = 0.0
        for idx, candidate in enumerate(self.texts):
            score = self._simple_similarity(target, candidate)
            if score > best_score:
                best_score = score
                best_idx = idx
        return self.items[best_idx], best_score

    @staticmethod
    def _normalize(text: str) -> str:
        text = re.sub(r"[^a-z0-9\s]", " ", text.lower())
        return re.sub(r"\s+", " ", text).strip()

    @staticmethod
    def _simple_similarity(a: str, b: str) -> float:
        if not a or not b:
            return 0.0
        tokens_a = set(a.split())
        tokens_b = set(b.split())
        if not tokens_a or not tokens_b:
            return 0.0
        jaccard = len(tokens_a & tokens_b) / len(tokens_a | tokens_b)
        ratio = SequenceMatcher(None, a, b).ratio()
        return (jaccard * 0.6) + (ratio * 0.4)


class OpenAIParser:
    def __init__(self, items: List[FoodItem], api_key: str, model: str) -> None:
        if not _OPENAI_AVAILABLE:
            raise RuntimeError("openai package is not installed.")

        self.client = OpenAI(api_key=api_key)
        self.model = model
        self.last_error: Optional[str] = None
        self.items_by_id = {item.id: item for item in items}
        self.name_to_id = self._build_name_index(items)
        self.system_prompt = build_system_prompt(items)

    def parse(self, text: str) -> Optional[ParsedOutput]:
        self.last_error = None
        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": self.system_prompt},
                    {"role": "user", "content": text},
                ],
                temperature=0,
                response_format={"type": "json_object"},
                max_tokens=400,
            )
        except Exception as exc:  # pragma: no cover - network errors
            self.last_error = str(exc)
            logger.warning("OpenAI request failed: %s", exc)
            return None

        raw = ""
        try:
            raw = response.choices[0].message.content or ""
        except Exception:
            raw = ""
        raw = raw.strip()
        if not raw:
            self.last_error = "empty_response"
            logger.warning("OpenAI returned empty response.")
            return None

        payload = extract_json_payload(raw)
        if payload is None:
            self.last_error = "invalid_json"
            logger.warning("OpenAI returned non-JSON: %s", raw)
            return None

        return self._build_output(payload)

    def _build_output(self, payload: dict) -> ParsedOutput:
        items: List[ParsedItem] = []
        unclear: List[str] = []

        raw_items = payload.get("items", [])
        if isinstance(raw_items, list):
            for entry in raw_items:
                if not isinstance(entry, dict):
                    continue
                item_id = str(entry.get("id") or "").strip()
                name = str(entry.get("name") or "").strip()
                if not item_id and name:
                    item_id = self.name_to_id.get(name.lower(), "")

                if not item_id or item_id not in self.items_by_id:
                    label = name or item_id
                    if label:
                        unclear.append(label)
                    continue

                quantity = parse_numeric(entry.get("quantity"))
                unit = normalize_unit(entry.get("unit"))
                items.append(
                    ParsedItem(
                        item_id=item_id,
                        quantity=quantity,
                        unit=unit,
                        raw=name or item_id,
                    )
                )

        raw_unclear = payload.get("unclear", [])
        if isinstance(raw_unclear, list):
            for entry in raw_unclear:
                label = str(entry).strip()
                if label:
                    unclear.append(label)

        return ParsedOutput(items=items, unclear=unclear)

    @staticmethod
    def _build_name_index(items: List[FoodItem]) -> Dict[str, str]:
        mapping: Dict[str, str] = {}
        for item in items:
            for name in item.all_names():
                mapping[name.lower()] = item.id
        return mapping


class GeminiParser:
    def __init__(self, items: List[FoodItem], model: str) -> None:
        if not _GEMINI_AVAILABLE:
            raise RuntimeError("google-genai package is not installed.")

        self.client = genai.Client()
        self.model = model
        self.last_error: Optional[str] = None
        self.items_by_id = {item.id: item for item in items}
        self.name_to_id = OpenAIParser._build_name_index(items)
        self.system_prompt = build_system_prompt(items)

    def parse(self, text: str) -> Optional[ParsedOutput]:
        self.last_error = None
        prompt = f"{self.system_prompt}\n\nТекст пользователя: {text}"
        try:
            response = self.client.models.generate_content(
                model=self.model,
                contents=prompt,
            )
        except Exception as exc:  # pragma: no cover - network errors
            self.last_error = str(exc)
            logger.warning("Gemini request failed: %s", exc)
            return None

        raw = getattr(response, "text", "") or ""
        raw = raw.strip()
        if not raw:
            self.last_error = "empty_response"
            logger.warning("Gemini returned empty response.")
            return None

        payload = extract_json_payload(raw)
        if payload is None:
            self.last_error = "invalid_json"
            logger.warning("Gemini returned non-JSON: %s", raw)
            return None

        return OpenAIParser._build_output(self, payload)


class ClaudeParser:
    def __init__(self, items: List[FoodItem], api_key: str, model: str) -> None:
        if not _ANTHROPIC_AVAILABLE:
            raise RuntimeError("anthropic package is not installed.")

        self.client = Anthropic(api_key=api_key)
        self.model = model
        self.last_error: Optional[str] = None
        self.items_by_id = {item.id: item for item in items}
        self.name_to_id = OpenAIParser._build_name_index(items)
        self.system_prompt = build_system_prompt(items)

    def parse(self, text: str) -> Optional[ParsedOutput]:
        self.last_error = None
        try:
            message = self.client.messages.create(
                model=self.model,
                max_tokens=400,
                temperature=0,
                system=self.system_prompt,
                messages=[
                    {
                        "role": "user",
                        "content": [{"type": "text", "text": text}],
                    }
                ],
            )
        except Exception as exc:  # pragma: no cover - network errors
            self.last_error = str(exc)
            logger.warning("Claude request failed: %s", exc)
            return None

        raw_parts: List[str] = []
        try:
            for block in message.content or []:
                text_part = getattr(block, "text", None)
                if isinstance(text_part, str):
                    raw_parts.append(text_part)
        except Exception:
            raw_parts = []

        raw = "".join(raw_parts).strip()
        if not raw:
            self.last_error = "empty_response"
            logger.warning("Claude returned empty response.")
            return None

        payload = extract_json_payload(raw)
        if payload is None:
            self.last_error = "invalid_json"
            logger.warning("Claude returned non-JSON: %s", raw)
            return None

        return OpenAIParser._build_output(self, payload)


class CalorieEstimator:
    def __init__(
        self,
        db_path: str,
        model_name: str,
        threshold: float = 0.45,
        use_neural: bool = True,
        ai_mode: str = "local",
        openai_api_key: str = "",
        openai_model: str = "gpt-4o-mini",
        gemini_model: str = "gemini-3-flash-preview",
        anthropic_api_key: str = "",
        anthropic_model: str = "claude-sonnet-4-20250514",
    ) -> None:
        self.items = load_food_db(db_path)
        self.items_by_id = {item.id: item for item in self.items}
        self.threshold = threshold
        self.ai_mode = ai_mode
        self.remote_requested = ai_mode != "local"
        self.matcher = self._build_matcher(model_name, use_neural)
        self.remote_parser = self._build_remote_parser(
            ai_mode,
            openai_api_key,
            openai_model,
            gemini_model,
            anthropic_api_key,
            anthropic_model,
        )

    def _build_matcher(self, model_name: str, use_neural: bool) -> BaseMatcher:
        if not use_neural:
            logger.info("USE_NEURAL=0. Using fallback matcher only.")
            return FallbackMatcher(self.items)

        if _SENTENCE_TRANSFORMERS_AVAILABLE:
            try:
                matcher = NeuralMatcher(self.items, model_name)
                logger.info("Loaded neural model: %s", model_name)
                return matcher
            except Exception as exc:  # pragma: no cover - runtime fallback
                logger.warning("Neural model failed to load (%s). Falling back.", exc)
        else:
            logger.warning("sentence-transformers not available. Using fallback matcher.")
        return FallbackMatcher(self.items)

    def _build_remote_parser(
        self,
        ai_mode: str,
        openai_api_key: str,
        openai_model: str,
        gemini_model: str,
        anthropic_api_key: str,
        anthropic_model: str,
    ) -> Optional[object]:
        if ai_mode == "openai":
            try:
                parser = OpenAIParser(self.items, api_key=openai_api_key, model=openai_model)
                logger.info("OpenAI mode enabled with model: %s", openai_model)
                return parser
            except Exception as exc:
                logger.warning("Failed to init OpenAI parser (%s).", exc)
                return None
        if ai_mode == "gemini":
            try:
                parser = GeminiParser(self.items, model=gemini_model)
                logger.info("Gemini mode enabled with model: %s", gemini_model)
                return parser
            except Exception as exc:
                logger.warning("Failed to init Gemini parser (%s).", exc)
                return None
        if ai_mode == "claude":
            try:
                parser = ClaudeParser(self.items, api_key=anthropic_api_key, model=anthropic_model)
                logger.info("Claude mode enabled with model: %s", anthropic_model)
                return parser
            except Exception as exc:
                logger.warning("Failed to init Claude parser (%s).", exc)
                return None
        return None

    def estimate_details(self, text: str) -> EstimateResult:
        if self.remote_parser:
            parsed = self.remote_parser.parse(text)
            if parsed is not None:
                return self._estimate_from_parsed(parsed)

        result = self._estimate_from_text(text)
        if self.remote_requested:
            provider = {
                "openai": "OpenAI",
                "gemini": "Gemini",
                "claude": "Claude",
            }.get(self.ai_mode, "ИИ")
            warning = (
                f"{provider} режим недоступен, использован локальный парсер. "
                "Проверьте API ключ, модель и зависимости."
            )
            return EstimateResult(
                total_calories=result.total_calories,
                lines=result.lines,
                unclear=result.unclear,
                error_message=result.error_message,
                warning=warning,
            )
        return result

    def estimate(self, text: str) -> str:
        return self.format_result(self.estimate_details(text))

    def format_result(self, result: EstimateResult) -> str:
        if result.error_message:
            if result.warning:
                return f"{result.error_message}\n{result.warning}"
            return result.error_message

        lines = [f"Оценка всего: ~{round_calories(result.total_calories)} ккал"]
        lines.extend([f"- {line}" for line in result.lines])

        if result.unclear:
            lines.append(
                "Не удалось распознать: "
                f"{', '.join(result.unclear)}. Уточните эти позиции."
            )

        if result.warning:
            lines.append(result.warning)

        lines.append("Примечание: это оценка, реальные порции и рецепты отличаются.")
        return "\n".join(lines)

    def _estimate_from_text(self, text: str) -> EstimateResult:
        text = maybe_translate(text)
        segments = split_food_items(text)
        if not segments:
            return EstimateResult(
                total_calories=0,
                lines=[],
                unclear=[],
                error_message=(
                    "Не нашел продукты в сообщении. "
                    "Попробуйте, например: \"2 slices of pizza and a banana\"."
                ),
            )

        total = 0.0
        matched_lines: List[str] = []
        unclear: List[str] = []

        for segment in segments:
            qty, unit = extract_quantity_and_unit(segment)
            cleaned = strip_quantity_units(segment)
            candidate_text = cleaned or segment

            item, score = self.matcher.match(candidate_text)
            if score < self.threshold:
                unclear.append(segment.strip())
                continue

            calories, unit_used = estimate_item_calories(item, qty, unit)
            total += calories
            line = format_item_line(item, calories, qty, unit_used)
            matched_lines.append(line)

        if not matched_lines:
            return EstimateResult(
                total_calories=0,
                lines=[],
                unclear=unclear,
                error_message=(
                    "Не смог уверенно определить продукты. "
                    "Уточните, например: \"1 cup oatmeal and 2 eggs\"."
                ),
            )

        return EstimateResult(
            total_calories=total,
            lines=matched_lines,
            unclear=unclear,
        )

    def _estimate_from_parsed(self, parsed: ParsedOutput) -> EstimateResult:
        if not parsed.items:
            return EstimateResult(
                total_calories=0,
                lines=[],
                unclear=parsed.unclear,
                error_message=(
                    "Не смог распознать продукты. "
                    "Попробуйте добавить детали порций."
                ),
            )

        total = 0.0
        matched_lines: List[str] = []
        unclear = list(parsed.unclear)

        for entry in parsed.items:
            item = self.items_by_id.get(entry.item_id)
            if not item:
                if entry.raw:
                    unclear.append(entry.raw)
                continue

            calories, unit_used = estimate_item_calories(
                item, entry.quantity, entry.unit
            )
            total += calories
            line = format_item_line(item, calories, entry.quantity, unit_used)
            matched_lines.append(line)

        if not matched_lines:
            return EstimateResult(
                total_calories=0,
                lines=[],
                unclear=unclear,
                error_message=(
                    "Не смог распознать продукты. "
                    "Попробуйте написать проще."
                ),
            )

        return EstimateResult(
            total_calories=total,
            lines=matched_lines,
            unclear=unclear,
        )


def load_food_db(path: str) -> List[FoodItem]:
    with open(path, "r", encoding="utf-8") as handle:
        raw_items = json.load(handle)

    items: List[FoodItem] = []
    for raw in raw_items:
        items.append(
            FoodItem(
                id=raw["id"],
                name=raw["name"],
                aliases=raw.get("aliases", []),
                unit_calories=raw["unit_calories"],
                serving_description=raw.get("serving_description", "1 serving"),
                calories_per_100g=raw.get("calories_per_100g"),
                calories_per_100ml=raw.get("calories_per_100ml"),
            )
        )
    return items


def split_food_items(text: str) -> List[str]:
    if not text:
        return []

    protected = text
    for phrase in PROTECTED_PHRASES:
        pattern = re.compile(re.escape(phrase), re.IGNORECASE)
        protected = pattern.sub(phrase.replace(" and ", " & "), protected)

    parts = re.split(
        r"\s*(?:,|;|\+|\band\b|\bи\b)\s*", protected, flags=re.IGNORECASE
    )
    cleaned = []
    for part in parts:
        restored = part.replace(" & ", " and ")
        restored = restored.strip()
        if restored:
            cleaned.append(restored)
    return cleaned


def contains_cyrillic(text: str) -> bool:
    return bool(re.search(r"[\u0400-\u04FF]", text))


def translate_russian_to_english(text: str) -> str:
    translated = text.lower().replace("ё", "е")
    for pattern, replacement in RU_TRANSLATIONS:
        translated = re.sub(pattern, replacement, translated)
    return translated


def maybe_translate(text: str) -> str:
    if contains_cyrillic(text):
        return translate_russian_to_english(text)
    return text


def extract_quantity_and_unit(text: str) -> Tuple[Optional[float], Optional[str]]:
    lower = text.lower()
    normalized = re.sub(r"[.,]", " ", lower)
    qty = parse_fraction_number(normalized)

    if qty is None:
        qty = parse_word_number(normalized)

    unit = None
    for word in UNIT_WORDS:
        if re.search(rf"\b{re.escape(word)}\b", normalized):
            unit = UNIT_MAP[word]
            break

    return qty, unit


def parse_fraction_number(text: str) -> Optional[float]:
    text = text.replace(",", ".")
    match = re.search(r"(\d+)\s+(\d+)/(\d+)", text)
    if match:
        whole = float(match.group(1))
        numerator = float(match.group(2))
        denominator = float(match.group(3))
        if denominator != 0:
            return whole + (numerator / denominator)

    match = re.search(r"(\d+)/(\d+)", text)
    if match:
        numerator = float(match.group(1))
        denominator = float(match.group(2))
        if denominator != 0:
            return numerator / denominator

    match = re.search(r"\b\d+(?:\.\d+)?\b", text)
    if match:
        return float(match.group(0))

    return None


def parse_word_number(text: str) -> Optional[float]:
    for word, value in WORD_NUMBERS.items():
        if re.search(rf"\b{re.escape(word)}\b", text):
            return float(value)
    return None


def strip_quantity_units(text: str) -> str:
    cleaned = text.lower()
    cleaned = re.sub(r"[.,]", " ", cleaned)
    cleaned = re.sub(r"\b\d+\s+\d+/\d+\b", " ", cleaned)
    cleaned = re.sub(r"\b\d+/\d+\b", " ", cleaned)
    cleaned = re.sub(r"\b\d+(?:\.\d+)?\b", " ", cleaned)

    for word in UNIT_WORDS:
        cleaned = re.sub(rf"\b{re.escape(word)}\b", " ", cleaned)

    for word in STOPWORDS:
        cleaned = re.sub(rf"\b{re.escape(word)}\b", " ", cleaned)

    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned


def estimate_item_calories(
    item: FoodItem, qty: Optional[float], unit: Optional[str]
) -> Tuple[float, str]:
    quantity = qty if qty is not None else 1.0
    selected_unit = unit or "serving"

    if selected_unit in {"g", "kg", "oz"} and item.calories_per_100g:
        grams = quantity
        if selected_unit == "kg":
            grams *= 1000
        elif selected_unit == "oz":
            grams *= 28.3495
        calories = grams / 100 * item.calories_per_100g
        return calories, selected_unit

    if selected_unit in {"ml", "l"} and item.calories_per_100ml:
        ml = quantity if selected_unit == "ml" else quantity * 1000
        calories = ml / 100 * item.calories_per_100ml
        return calories, selected_unit

    unit_calories = item.unit_calories.get(selected_unit)
    if unit_calories is None:
        selected_unit = "serving"
        unit_calories = item.unit_calories.get("serving", 0)

    calories = quantity * unit_calories
    return calories, selected_unit


def format_item_line(
    item: FoodItem, calories: float, qty: Optional[float], unit: str
) -> str:
    quantity = qty if qty is not None else 1.0
    qty_text = format_quantity_unit(quantity, unit)
    return f"{qty_text} {item.name}: ~{round_calories(calories)} ккал"


def format_quantity_unit(quantity: float, unit: str) -> str:
    if unit in {"g", "kg", "oz", "ml", "l"}:
        return f"{trim_float(quantity)} {unit}"

    label = unit
    if quantity != 1 and not unit.endswith("s"):
        label = f"{unit}s"
    return f"{trim_float(quantity)} {label}"


def trim_float(value: float) -> str:
    if value.is_integer():
        return str(int(value))
    return f"{value:.2f}".rstrip("0").rstrip(".")


def round_calories(value: float) -> int:
    if value <= 0:
        return 0
    return int(5 * round(value / 5))


def normalize_unit(value: Optional[str]) -> Optional[str]:
    if not value:
        return None
    unit = str(value).strip().lower()
    if unit in UNIT_MAP:
        return UNIT_MAP[unit]
    if unit in ALLOWED_UNITS:
        return unit
    if unit.endswith("s") and unit[:-1] in ALLOWED_UNITS:
        return unit[:-1]
    return None


def parse_numeric(value: object) -> Optional[float]:
    if value is None:
        return None
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str):
        text = value.strip().lower()
        if not text:
            return None
        parsed = parse_fraction_number(text)
        if parsed is not None:
            return parsed
        parsed = parse_word_number(text)
        if parsed is not None:
            return parsed
        try:
            return float(text)
        except ValueError:
            return None
    return None


def extract_json_payload(text: str) -> Optional[dict]:
    match = re.search(r"\{.*\}", text, flags=re.DOTALL)
    if not match:
        return None
    snippet = match.group(0)
    try:
        payload = json.loads(snippet)
    except json.JSONDecodeError:
        return None
    if not isinstance(payload, dict):
        return None
    return payload


def extract_response_text(response: object) -> str:
    output_text = getattr(response, "output_text", None)
    if isinstance(output_text, str):
        return output_text

    parts: List[str] = []
    try:
        for output in getattr(response, "output", []) or []:
            for content in getattr(output, "content", []) or []:
                text = getattr(content, "text", None)
                if isinstance(text, str):
                    parts.append(text)
    except Exception:
        return ""

    return "".join(parts)
