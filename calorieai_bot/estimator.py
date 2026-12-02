"""Локальная оценка калорий: разбор текста + поиск по базе продуктов.

Работает без интернета и без API-ключей. Сопоставление — fuzzy-поиск
(rapidfuzz) по названиям и синонимам с простым стеммингом русских слов;
опционально — гибрид с эмбеддингами sentence-transformers (USE_NEURAL=1).
"""

from __future__ import annotations

import json
import logging
import re
import threading
from dataclasses import dataclass
from pathlib import Path

from rapidfuzz import fuzz

from .models import EstimateResult, FoodEntry, trim_float

logger = logging.getLogger(__name__)

DEFAULT_DB_PATH = Path(__file__).resolve().parent / "data" / "food_db.json"

UNIT_MAP = {
    # масса
    "граммов": "g",
    "грамма": "g",
    "граммы": "g",
    "грамм": "g",
    "гр": "g",
    "г": "g",
    "grams": "g",
    "gram": "g",
    "g": "g",
    "килограмма": "kg",
    "килограммы": "kg",
    "килограмм": "kg",
    "кг": "kg",
    "kilograms": "kg",
    "kilogram": "kg",
    "kg": "kg",
    "ounces": "oz",
    "ounce": "oz",
    "oz": "oz",
    # объём
    "миллилитров": "ml",
    "миллилитра": "ml",
    "миллилитры": "ml",
    "миллилитр": "ml",
    "мл": "ml",
    "milliliters": "ml",
    "milliliter": "ml",
    "ml": "ml",
    "литров": "l",
    "литра": "l",
    "литры": "l",
    "литр": "l",
    "л": "l",
    "liters": "l",
    "liter": "l",
    "l": "l",
    "стаканов": "cup",
    "стакана": "cup",
    "стаканы": "cup",
    "стакан": "cup",
    "чашек": "cup",
    "чашки": "cup",
    "чашку": "cup",
    "чашка": "cup",
    "кружек": "cup",
    "кружки": "cup",
    "кружку": "cup",
    "кружка": "cup",
    "cups": "cup",
    "cup": "cup",
    "столовых ложек": "tbsp",
    "столовые ложки": "tbsp",
    "столовая ложка": "tbsp",
    "столовую ложку": "tbsp",
    "ст л": "tbsp",
    "tablespoons": "tbsp",
    "tablespoon": "tbsp",
    "tbsp": "tbsp",
    "чайных ложек": "tsp",
    "чайные ложки": "tsp",
    "чайная ложка": "tsp",
    "чайную ложку": "tsp",
    "ч л": "tsp",
    "ложек": "tsp",
    "ложки": "tsp",
    "ложку": "tsp",
    "ложка": "tsp",
    "teaspoons": "tsp",
    "teaspoon": "tsp",
    "tsp": "tsp",
    # штучные
    "ломтиков": "slice",
    "ломтика": "slice",
    "ломтики": "slice",
    "ломтик": "slice",
    "slices": "slice",
    "slice": "slice",
    "кусочков": "piece",
    "кусочка": "piece",
    "кусочки": "piece",
    "кусочек": "piece",
    "кусков": "piece",
    "куска": "piece",
    "куски": "piece",
    "кусок": "piece",
    "штук": "piece",
    "штуки": "piece",
    "штуку": "piece",
    "штука": "piece",
    "шт": "piece",
    "долек": "piece",
    "дольки": "piece",
    "дольку": "piece",
    "долька": "piece",
    "pieces": "piece",
    "piece": "piece",
    "items": "item",
    "item": "item",
    "порций": "serving",
    "порции": "serving",
    "порцию": "serving",
    "порция": "serving",
    "упаковки": "serving",
    "упаковку": "serving",
    "упаковка": "serving",
    "пачки": "serving",
    "пачку": "serving",
    "пачка": "serving",
    "servings": "serving",
    "serving": "serving",
    "банок": "can",
    "банки": "can",
    "банку": "can",
    "банка": "can",
    "cans": "can",
    "can": "can",
    "бутылок": "bottle",
    "бутылки": "bottle",
    "бутылку": "bottle",
    "бутылка": "bottle",
    "bottles": "bottle",
    "bottle": "bottle",
    "бокалов": "glass",
    "бокала": "glass",
    "бокалы": "glass",
    "бокал": "glass",
    "glasses": "glass",
    "glass": "glass",
    "роллов": "roll",
    "rolls": "roll",
    "roll": "roll",
    "тарелок": "bowl",
    "тарелки": "bowl",
    "тарелку": "bowl",
    "тарелка": "bowl",
    "мисок": "bowl",
    "миски": "bowl",
    "миску": "bowl",
    "миска": "bowl",
    "bowls": "bowl",
    "bowl": "bowl",
}
UNIT_WORDS = sorted(UNIT_MAP, key=len, reverse=True)
_UNIT_RE = re.compile(r"(?<![\w])(" + "|".join(re.escape(w) for w in UNIT_WORDS) + r")(?![\w])")

UNIT_LABELS_RU = {
    "g": "г",
    "kg": "кг",
    "oz": "унц.",
    "ml": "мл",
    "l": "л",
    "serving": "порц.",
    "slice": "ломт.",
    "piece": "шт.",
    "item": "шт.",
    "cup": "стак.",
    "tbsp": "ст. л.",
    "tsp": "ч. л.",
    "can": "банка",
    "bottle": "бут.",
    "glass": "бокал",
    "roll": "ролл",
    "bowl": "тарелка",
}

WORD_NUMBERS = {
    "one": 1,
    "один": 1,
    "одна": 1,
    "одно": 1,
    "одну": 1,
    "two": 2,
    "два": 2,
    "две": 2,
    "пара": 2,
    "пару": 2,
    "couple": 2,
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
    "несколько": 3,
    "half": 0.5,
    "половина": 0.5,
    "половину": 0.5,
    "пол": 0.5,
    "quarter": 0.25,
    "четверть": 0.25,
    "полтора": 1.5,
    "полторы": 1.5,
}

STOPWORDS = {
    "of",
    "a",
    "an",
    "the",
    "some",
    "my",
    "for",
    "with",
    "to",
    "in",
    "on",
    "и",
    "с",
    "со",
    "на",
    "по",
    "к",
    "из",
    "у",
    "в",
    "я",
    "съел",
    "съела",
    "выпил",
    "выпила",
    "поел",
    "поела",
    "немного",
    "ещё",
    "еще",
    "small",
    "medium",
    "large",
    "big",
    "huge",
}

SIZE_HINTS = [
    (re.compile(r"\b(small|маленьк\w*)"), 0.8),
    (re.compile(r"\bнебольш\w*"), 0.85),
    (re.compile(r"\b(large|big|больш\w*)"), 1.3),
    (re.compile(r"\b(huge|огромн\w*|гигантск\w*)"), 1.6),
]

PROTECTED_PHRASES = ["mac and cheese", "fish and chips", "peanut butter and jelly"]

_RU_ENDINGS = sorted(
    "иями ями ами ого его ому ему ыми ими ой ей ий ый ая яя ое ее ые ие ую юю ам ям ах ях ом ем ов ев "
    "а я ы и у ю е о ь й".split(),
    key=len,
    reverse=True,
)


def normalize(text: str) -> str:
    text = text.lower().replace("ё", "е")
    text = re.sub(r"[^a-z0-9а-я\s]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def stem(word: str) -> str:
    """Очень простой стеммер: отрезает типичные русские окончания."""
    if len(word) <= 3 or not re.search(r"[а-я]", word):
        return word
    for ending in _RU_ENDINGS:
        if word.endswith(ending) and len(word) - len(ending) >= 3:
            return word[: -len(ending)]
    return word


def stem_text(text: str) -> str:
    return " ".join(stem(w) for w in normalize(text).split() if w not in STOPWORDS)


@dataclass(frozen=True)
class FoodItem:
    id: str
    name: str
    name_ru: str
    aliases: tuple[str, ...]
    unit_calories: dict[str, float]
    serving_description: str
    calories_per_100g: float | None = None
    calories_per_100ml: float | None = None

    def all_names(self) -> list[str]:
        return [self.name, self.name_ru, *self.aliases]


def load_food_db(path: Path | str = DEFAULT_DB_PATH) -> list[FoodItem]:
    with open(path, encoding="utf-8") as handle:
        raw_items = json.load(handle)
    return [
        FoodItem(
            id=raw["id"],
            name=raw["name"],
            name_ru=raw.get("name_ru", raw["name"]),
            aliases=tuple(raw.get("aliases", [])),
            unit_calories=raw["unit_calories"],
            serving_description=raw.get("serving_description", "1 serving"),
            calories_per_100g=raw.get("calories_per_100g"),
            calories_per_100ml=raw.get("calories_per_100ml"),
        )
        for raw in raw_items
    ]


# --------------------------------------------------------------------------- #
# Сопоставление с базой
# --------------------------------------------------------------------------- #


class FuzzyMatcher:
    def __init__(self, items: list[FoodItem]) -> None:
        self.items = items
        self.names = [[stem_text(n) for n in item.all_names() if n.strip()] for item in items]

    TOKEN_MIN_SIMILARITY = 0.85

    @classmethod
    def _coverage(cls, source: list[str], target: list[str]) -> float:
        """Какая доля слов source нашлась (с опечатками) среди слов target."""
        total = 0.0
        for word in source:
            best = max(fuzz.ratio(word, other) for other in target) / 100
            total += best if best >= cls.TOKEN_MIN_SIMILARITY else 0.0
        return total / len(source)

    @classmethod
    def similarity(cls, query: str, candidate: str) -> float:
        if not query or not candidate:
            return 0.0
        if query == candidate:
            return 1.0
        q_tokens, c_tokens = query.split(), candidate.split()
        # Важнее покрыть слова запроса, но полное совпадение с названием тоже ценим:
        # «пицца пепперони» предпочтёт пепперони, а не просто «пицца».
        return 0.7 * cls._coverage(q_tokens, c_tokens) + 0.3 * cls._coverage(c_tokens, q_tokens)

    def scores(self, text: str) -> list[float]:
        query = stem_text(text)
        return [max((self.similarity(query, n) for n in names), default=0.0) for names in self.names]

    def match(self, text: str) -> tuple[FoodItem, float]:
        scores = self.scores(text)
        best = max(range(len(scores)), key=scores.__getitem__)
        return self.items[best], scores[best]


class HybridMatcher(FuzzyMatcher):
    """Fuzzy + косинусная близость эмбеддингов (sentence-transformers)."""

    def __init__(self, items: list[FoodItem], model_name: str) -> None:
        super().__init__(items)
        import numpy as np
        from sentence_transformers import SentenceTransformer

        self._np = np
        self.model = SentenceTransformer(model_name)
        texts = ["; ".join(item.all_names()) for item in items]
        self.embeddings = self.model.encode(texts, normalize_embeddings=True, show_progress_bar=False)

    def match(self, text: str) -> tuple[FoodItem, float]:
        np = self._np
        query = self.model.encode([text], normalize_embeddings=True, show_progress_bar=False)[0]
        neural = np.clip(self.embeddings @ query, 0, 1)
        lexical = self.scores(text)
        combined = [float(neural[i]) * 0.5 + lexical[i] * 0.5 for i in range(len(self.items))]
        best = max(range(len(combined)), key=combined.__getitem__)
        return self.items[best], combined[best]


# --------------------------------------------------------------------------- #
# Разбор текста
# --------------------------------------------------------------------------- #


def split_food_items(text: str) -> list[str]:
    if not text:
        return []
    protected = text
    for phrase in PROTECTED_PHRASES:
        protected = re.sub(re.escape(phrase), phrase.replace(" and ", " & "), protected, flags=re.IGNORECASE)
    parts = re.split(r"\s*(?:,|;|\+|\n|\band\b|(?<!\w)и(?!\w)|(?<!\w)а также(?!\w))\s*", protected, flags=re.IGNORECASE)
    return [p.replace(" & ", " and ").strip(" .!") for p in parts if p and p.strip(" .!")]


def _prepare(text: str) -> str:
    lower = text.lower().replace("ё", "е")
    lower = re.sub(r"(?<=\d)(?=[a-zа-я])", " ", lower)
    lower = re.sub(r"(?<=[a-zа-я])(?=\d)", " ", lower)
    lower = re.sub(r"\b(ст|ч)\s*\.\s*л\b\.?", r"\1 л", lower)
    return lower


def parse_number(text: str) -> float | None:
    text = text.replace(",", ".")
    match = re.search(r"(\d+)\s+(\d+)/(\d+)", text)
    if match and int(match.group(3)):
        return int(match.group(1)) + int(match.group(2)) / int(match.group(3))
    match = re.search(r"(\d+)/(\d+)", text)
    if match and int(match.group(2)):
        return int(match.group(1)) / int(match.group(2))
    match = re.search(r"\d+(?:\.\d+)?", text)
    if match:
        return float(match.group(0))
    for word in re.findall(r"[a-zа-я]+", text):
        if word in WORD_NUMBERS:
            return float(WORD_NUMBERS[word])
    return None


def extract_quantity_and_unit(text: str) -> tuple[float | None, str | None]:
    prepared = _prepare(text)
    qty = parse_number(prepared)
    unit_match = _UNIT_RE.search(re.sub(r"[.,]", " ", prepared))
    return qty, UNIT_MAP[unit_match.group(1)] if unit_match else None


def extract_size_multiplier(text: str) -> float:
    lowered = text.lower().replace("ё", "е")
    for pattern, value in SIZE_HINTS:
        if pattern.search(lowered):
            return value
    return 1.0


def strip_quantity_units(text: str) -> str:
    cleaned = re.sub(r"[.,/]", " ", _prepare(text))
    cleaned = re.sub(r"\d+(?:\.\d+)?", " ", cleaned)
    cleaned = _UNIT_RE.sub(" ", cleaned)
    words = [
        w
        for w in cleaned.split()
        if w not in STOPWORDS and w not in WORD_NUMBERS and not any(p.match(w) for p, _ in SIZE_HINTS)
    ]
    return " ".join(words)


def estimate_item_calories(
    item: FoodItem, qty: float | None, unit: str | None, size_multiplier: float = 1.0
) -> tuple[float, float, str]:
    """Возвращает (калории, количество, единица)."""
    quantity = qty if qty is not None else 1.0
    if unit is None:
        unit = "piece" if "piece" in item.unit_calories else "serving"

    if unit in {"g", "kg", "oz"} and item.calories_per_100g:
        grams = quantity * {"g": 1, "kg": 1000, "oz": 28.3495}[unit]
        return grams / 100 * item.calories_per_100g, quantity, unit
    if unit in {"ml", "l"} and (item.calories_per_100ml or item.calories_per_100g):
        ml = quantity * (1000 if unit == "l" else 1)
        per_100 = item.calories_per_100ml or item.calories_per_100g
        return ml / 100 * per_100, quantity, unit

    unit_calories = item.unit_calories.get(unit)
    if unit_calories is None:
        # «кусок» пиццы = ломтик, «штука» = порция и т.п.
        for alias in ("slice", "piece", "item", "serving"):
            if unit in {"slice", "piece", "item", "serving"} and alias in item.unit_calories:
                unit_calories = item.unit_calories[alias]
                break
    if unit_calories is None:
        if unit in {"g", "kg", "oz", "ml", "l"}:
            # Нет данных на 100 г — считаем по порции, но честно показываем порции.
            quantity = 1.0
        unit = "serving"
        unit_calories = item.unit_calories.get("serving", 0)

    return quantity * unit_calories * size_multiplier, quantity, unit


def format_amount(quantity: float, unit: str) -> str:
    return f"{trim_float(quantity)} {UNIT_LABELS_RU.get(unit, unit)}"


# --------------------------------------------------------------------------- #
# Локальный оценщик
# --------------------------------------------------------------------------- #


class LocalEstimator:
    mode = "local"

    def __init__(
        self,
        db_path: Path | str = DEFAULT_DB_PATH,
        threshold: float = 0.5,
        use_neural: bool = False,
        model_name: str = "",
    ) -> None:
        self.items = load_food_db(db_path)
        self.threshold = threshold
        self.use_neural = use_neural
        self.model_name = model_name
        self._matcher: FuzzyMatcher | None = None
        self._lock = threading.Lock()
        self.matcher_name = "fuzzy"

    @property
    def matcher(self) -> FuzzyMatcher:
        # Ленивая загрузка: нейромодель грузится только при первом использовании.
        if self._matcher is None:
            with self._lock:
                if self._matcher is None:
                    self._matcher = self._build_matcher()
        return self._matcher

    def _build_matcher(self) -> FuzzyMatcher:
        if self.use_neural:
            try:
                matcher = HybridMatcher(self.items, self.model_name)
                self.matcher_name = f"hybrid ({self.model_name})"
                logger.info("Загружена нейромодель: %s", self.model_name)
                return matcher
            except Exception as exc:
                logger.warning("Нейромодель недоступна (%s), использую fuzzy-поиск.", exc)
        return FuzzyMatcher(self.items)

    def _match_one(self, text: str) -> tuple[FoodItem | None, float]:
        item, score = self.matcher.match(strip_quantity_units(text) or text)
        return (item if score >= self.threshold else None), score

    def _match_segment(self, segment: str) -> list[tuple[str, FoodItem | None]]:
        """«кофе с молоком» — одно блюдо, а «гречка с курицей» — два продукта."""
        item, score = self._match_one(segment)
        parts = re.split(r"\s+(?:с|со|with)\s+", segment, flags=re.IGNORECASE)
        if score >= 0.95 or len(parts) < 2:
            return [(segment, item)]
        matched = [(part, self._match_one(part)[0]) for part in parts if part.strip()]
        if sum(1 for _, it in matched if it is not None) > (1 if item is not None else 0):
            return matched
        return [(segment, item)]

    def estimate(self, text: str) -> EstimateResult:
        segments = split_food_items(text)
        if not segments:
            return EstimateResult.failure("Не нашёл продукты в сообщении. Например: «2 куска пиццы и латте».")

        entries: list[FoodEntry] = []
        unclear: list[str] = []
        for segment in segments:
            for part, item in self._match_segment(segment):
                if item is None:
                    unclear.append(part)
                    continue
                qty, unit = extract_quantity_and_unit(part)
                calories, quantity, unit_used = estimate_item_calories(
                    item, qty, unit, size_multiplier=extract_size_multiplier(part)
                )
                entries.append(
                    FoodEntry(name=item.name_ru, calories=calories, amount=format_amount(quantity, unit_used))
                )

        if not entries:
            return EstimateResult.failure(
                "Не смог уверенно определить продукты. Попробуйте проще, например: «200 г гречки и 2 яйца».",
                unclear=unclear,
            )
        return EstimateResult(items=entries, unclear=unclear, source="local", model=self.matcher_name)
