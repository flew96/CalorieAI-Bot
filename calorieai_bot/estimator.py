import json
import logging
import re
import base64
from pathlib import Path
from dataclasses import dataclass
from difflib import SequenceMatcher
from typing import Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)
REMOTE_TIMEOUT_SECONDS = 20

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
    from rapidfuzz import fuzz

    _RAPIDFUZZ_AVAILABLE = True
except Exception:  # pragma: no cover - optional dependency
    _RAPIDFUZZ_AVAILABLE = False
 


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
    "штука": "piece",
    "штуки": "piece",
    "штук": "piece",
    "шт": "piece",
    "шт.": "piece",
    "кусочек": "piece",
    "долька": "piece",
    "порция": "serving",
    "порции": "serving",
    "порций": "serving",
    "упаковка": "serving",
    "упаковки": "serving",
    "пачка": "serving",
    "пачки": "serving",
    "пакет": "serving",
    "пакета": "serving",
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
    "банка": "can",
    "банки": "can",
    "банок": "can",
    "bottle": "bottle",
    "bottles": "bottle",
    "бутылка": "bottle",
    "бутылки": "bottle",
    "бутылок": "bottle",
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
    "couple": 2,
    "пара": 2,
    "несколько": 3,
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
    "small",
    "medium",
    "large",
    "big",
    "huge",
    "маленький",
    "маленькая",
    "маленькие",
    "небольшой",
    "небольшая",
    "небольшие",
    "средний",
    "средняя",
    "средние",
    "большой",
    "большая",
    "большие",
    "огромный",
    "огромная",
    "огромные",
}

RU_TRANSLATIONS = [
    (r"\bкуриная грудка\b", "chicken breast"),
    (r"\bкурица\b", "chicken"),
    (r"\bкуриное бедро\b|\bкуриные бедра\b", "chicken thigh"),
    (r"\bстейк\b", "steak"),
    (r"\bговядина\b", "beef"),
    (r"\bиндейка\b|\bгрудка индейки\b", "turkey breast"),
    (r"\bсвинина\b|\bсвиная отбивная\b", "pork chop"),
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
    (r"\bовсяные хлопья\b", "oat flakes"),
    (r"\bгречка\b|\bгречневая каша\b", "buckwheat"),
    (r"\bхлеб\b", "bread"),
    (r"\bхлеб ржаной\b|\bхлеб черный\b|\bчерный хлеб\b", "rye bread"),
    (r"\bбагет\b", "bagel"),
    (r"\bсалат\b", "salad"),
    (r"\bмолоко\b", "milk"),
    (r"\bйогурт\b", "yogurt"),
    (r"\bгреческий йогурт\b", "greek yogurt"),
    (r"\bтворог\b", "cottage cheese"),
    (r"\bкефир\b", "kefir"),
    (r"\bсметана\b", "sour cream"),
    (r"\bсыр\b", "cheese"),
    (r"\bмоцарелла\b", "mozzarella"),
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
    (r"\bпельмени\b", "dumplings"),
    (r"\bборщ\b", "borscht"),
    (r"\bбатончик\b", "granola bar"),
    (r"\bминдаль\b", "almonds"),
    (r"\bяблок(о|а|и)\b", "apple"),
    (r"\bбанан(ы|)\b", "banana"),
    (r"\bапельсин(ы|)\b", "orange"),
    (r"\bвиноград\b", "grapes"),
    (r"\bклубник(а|и)\b", "strawberries"),
    (r"\bчерник(а|и)\b|\bголубик(а|и)\b", "blueberries"),
    (r"\bавокадо\b", "avocado"),
    (r"\bпомидор(ы|)\b|\bтомат(ы|)\b", "tomato"),
    (r"\bогурец\b|\bогурцы\b", "cucumber"),
    (r"\bморковь\b|\bморковка\b", "carrot"),
    (r"\bброкколи\b", "broccoli"),
    (r"\bкартофель вареный\b|\bвареный картофель\b", "boiled potato"),
    (r"\bкартофельное пюре\b|\bпюре\b", "mashed potato"),
    (r"\bтунец\b", "tuna"),
    (r"\bкреветки\b", "shrimp"),
]

SIZE_HINTS = [
    (r"\bsmall\b", 0.8),
    (r"\bmedium\b", 1.0),
    (r"\blarge\b", 1.3),
    (r"\bbig\b", 1.3),
    (r"\bhuge\b", 1.6),
    (r"\bмаленьк", 0.8),
    (r"\bнебольш", 0.85),
    (r"\bсредн", 1.0),
    (r"\bбольш", 1.3),
    (r"\bогромн", 1.6),
    (r"\bгигант", 1.7),
]

EXTRA_ALIASES = {
    "apple": ["яблоко", "яблоки"],
    "banana": ["банан", "бананы"],
    "orange": ["апельсин", "апельсины"],
    "grapes": ["виноград"],
    "strawberries": ["клубника"],
    "blueberries": ["черника", "голубика"],
    "avocado": ["авокадо"],
    "bread_slice": ["хлеб", "тост", "батон"],
    "bagel": ["бейгл", "бублик"],
    "rice_cooked": ["рис"],
    "pasta_cooked": ["паста", "макароны"],
    "oatmeal_cooked": ["овсянка", "каша"],
    "cereal": ["хлопья", "мюсли"],
    "chicken_breast": ["куриная грудка", "курица"],
    "chicken_thigh": ["куриное бедро", "куриные бедра"],
    "steak": ["стейк", "говядина"],
    "turkey_breast": ["индейка", "грудка индейки"],
    "pork_chop": ["свинина", "отбивная"],
    "salmon": ["лосось"],
    "tuna_canned": ["тунец", "тунец консервированный"],
    "shrimp": ["креветки"],
    "egg": ["яйцо", "яйца"],
    "bacon": ["бекон"],
    "sausage": ["сосиска", "сосиски"],
    "pizza_cheese_slice": ["пицца", "сырная пицца"],
    "pizza_pepperoni_slice": ["пицца пепперони", "пепперони"],
    "burger": ["бургер", "гамбургер"],
    "cheeseburger": ["чизбургер"],
    "fries": ["фри", "картофель фри"],
    "salad": ["салат"],
    "salad_dressing": ["салат с заправкой"],
    "milk_whole": ["молоко"],
    "kefir": ["кефир"],
    "yogurt": ["йогурт"],
    "greek_yogurt": ["греческий йогурт"],
    "cottage_cheese": ["творог"],
    "sour_cream": ["сметана"],
    "cheddar_cheese": ["сыр", "чеддер"],
    "mozzarella": ["моцарелла"],
    "peanut_butter": ["арахисовая паста"],
    "olive_oil": ["оливковое масло"],
    "butter": ["сливочное масло"],
    "soda": ["газировка", "кола"],
    "coffee_black": ["кофе", "черный кофе"],
    "latte": ["латте"],
    "beer": ["пиво"],
    "wine": ["вино"],
    "ice_cream": ["мороженое"],
    "chocolate_bar": ["шоколад", "батончик шоколадный"],
    "cookie": ["печенье"],
    "pancake": ["блин", "блины"],
    "waffle": ["вафля", "вафли"],
    "taco": ["тако"],
    "burrito": ["буррито"],
    "sushi_roll": ["суши", "ролл", "роллы"],
    "granola_bar": ["батончик", "батончик мюсли"],
    "almonds": ["миндаль"],
    "baked_potato": ["картофель", "печеный картофель"],
    "potato_boiled": ["вареный картофель"],
    "mashed_potato": ["пюре", "картофельное пюре"],
    "sweet_potato": ["батат"],
    "buckwheat_cooked": ["гречка", "гречневая каша"],
    "oat_flakes": ["овсяные хлопья", "овсянка сухая"],
    "tomato": ["помидор", "томат"],
    "cucumber": ["огурец", "огурцы"],
    "carrot": ["морковь", "морковка"],
    "broccoli": ["брокколи"],
    "rye_bread_slice": ["ржаной хлеб", "черный хлеб"],
    "dumplings": ["пельмени"],
    "borscht": ["борщ"],
}

LLM_CALORIE_SCHEMA = {
    "type": "object",
    "properties": {
        "total_calories": {"type": "number"},
        "items": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "name": {"type": "string"},
                    "calories": {"type": "number"},
                    "quantity": {"anyOf": [{"type": "number"}, {"type": "null"}]},
                    "unit": {"anyOf": [{"type": "string"}, {"type": "null"}]},
                    "note": {"anyOf": [{"type": "string"}, {"type": "null"}]},
                },
                "required": ["name", "calories", "quantity", "unit", "note"],
                "additionalProperties": False,
            },
        },
        "unclear": {"type": "array", "items": {"type": "string"}},
        "assumptions": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["total_calories", "items", "unclear", "assumptions"],
    "additionalProperties": False,
}

DISPLAY_NAME_RU = {
    "apple": "яблоко",
    "banana": "банан",
    "orange": "апельсин",
    "grapes": "виноград",
    "strawberries": "клубника",
    "blueberries": "черника",
    "avocado": "авокадо",
    "bread_slice": "хлеб",
    "bagel": "багел",
    "rice_cooked": "рис (готовый)",
    "pasta_cooked": "паста (готовая)",
    "oatmeal_cooked": "овсянка (готовая)",
    "cereal": "хлопья",
    "chicken_breast": "куриная грудка",
    "steak": "стейк",
    "salmon": "лосось",
    "tuna_canned": "тунец",
    "shrimp": "креветки",
    "egg": "яйцо",
    "bacon": "бекон",
    "sausage": "сосиска",
    "pizza_cheese_slice": "пицца (сырная)",
    "pizza_pepperoni_slice": "пицца пепперони",
    "burger": "бургер",
    "cheeseburger": "чизбургер",
    "fries": "картофель фри",
    "salad": "салат",
    "salad_dressing": "салат с заправкой",
    "milk_whole": "молоко",
    "kefir": "кефир",
    "yogurt": "йогурт",
    "greek_yogurt": "греческий йогурт",
    "cottage_cheese": "творог",
    "sour_cream": "сметана",
    "cheddar_cheese": "сыр чеддер",
    "mozzarella": "моцарелла",
    "peanut_butter": "арахисовая паста",
    "olive_oil": "оливковое масло",
    "butter": "сливочное масло",
    "soda": "газировка",
    "coffee_black": "кофе (черный)",
    "latte": "латте",
    "beer": "пиво",
    "wine": "вино",
    "ice_cream": "мороженое",
    "chocolate_bar": "шоколад",
    "cookie": "печенье",
    "pancake": "блин",
    "waffle": "вафля",
    "taco": "тако",
    "burrito": "буррито",
    "sushi_roll": "суши-ролл",
    "dumplings": "пельмени",
    "borscht": "борщ",
    "granola_bar": "батончик мюсли",
    "almonds": "миндаль",
    "baked_potato": "запеченный картофель",
    "potato_boiled": "вареный картофель",
    "mashed_potato": "картофельное пюре",
    "sweet_potato": "батат",
    "buckwheat_cooked": "гречка (готовая)",
    "oat_flakes": "овсяные хлопья",
    "tomato": "помидор",
    "cucumber": "огурец",
    "carrot": "морковь",
    "broccoli": "брокколи",
    "rye_bread_slice": "ржаной хлеб",
    "chicken_thigh": "куриное бедро",
    "turkey_breast": "индейка (грудка)",
    "pork_chop": "свиная отбивная",
}

UNIT_LABELS_RU = {
    "serving": "порц.",
    "slice": "ломт.",
    "piece": "шт.",
    "item": "шт.",
    "cup": "стак.",
    "tbsp": "ст. л.",
    "tsp": "ч. л.",
    "can": "банка",
    "bottle": "бут.",
    "glass": "стак.",
    "roll": "ролл",
    "bowl": "миска",
}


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
        extra = EXTRA_ALIASES.get(self.id, [])
        return [self.name] + self.aliases + extra


@dataclass(frozen=True)
class EstimateResult:
    total_calories: float
    lines: List[str]
    unclear: List[str]
    error_message: Optional[str] = None
    warning: Optional[str] = None
    source: str = "local"

    @property
    def has_matches(self) -> bool:
        return bool(self.lines)

def build_calorie_system_prompt() -> str:
    units = ", ".join(ALLOWED_UNITS)
    return (
        "Ты помощник по питанию. Оцени калории по описанию еды.\n"
        "Отвечай только JSON без пояснений.\n"
        "Пиши названия продуктов по-русски.\n"
        "Если количество не указано — ставь null.\n"
        "Если единица не указана — ставь null.\n"
        f"Допустимые единицы: {units}.\n"
        "Старайся использовать конкретные данные порции из входа (вес, объем, количество штук), "
        "а не стандартные порции.\n"
        "Если точной порции нет, оцени по реалистичному визуальному размеру и добавь это в assumptions.\n"
        "total_calories должен быть суммой калорий items.\n"
        "Если не уверен — добавь позицию в unclear.\n"
        "assumptions — список допущений на русском."
    )


def build_image_calorie_prompt(caption: str = "") -> str:
    caption = (caption or "").strip()
    caption_block = f"\nКомментарий пользователя: {caption}" if caption else ""
    return (
        "Оцени калорийность еды на фото максимально точно. "
        "Если есть несколько блюд, перечисли каждое отдельно. "
        "Сначала определи количество порций/кусочков визуально. "
        "Если на упаковке или в кадре видны вес, объем, размер или пищевая ценность, используй эти данные в приоритете. "
        "Если данных недостаточно, сделай реалистичную оценку по размеру порции и явно укажи допущение в assumptions. "
        "Не используй стандартную порцию без необходимости. "
        "Если уверенность низкая, добавь пункты в unclear."
        f"{caption_block}"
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
        text = text.lower().replace("ё", "е")
        text = re.sub(r"[^a-z0-9а-я\s]", " ", text)
        return re.sub(r"\s+", " ", text).strip()

    @staticmethod
    def _simple_similarity(a: str, b: str) -> float:
        if not a or not b:
            return 0.0
        if a in b or b in a:
            return 1.0
        if _RAPIDFUZZ_AVAILABLE:
            return fuzz.token_set_ratio(a, b) / 100.0
        tokens_a = set(a.split())
        tokens_b = set(b.split())
        if not tokens_a or not tokens_b:
            return 0.0
        jaccard = len(tokens_a & tokens_b) / len(tokens_a | tokens_b)
        ratio = SequenceMatcher(None, a, b).ratio()
        return (jaccard * 0.6) + (ratio * 0.4)


class HybridMatcher(BaseMatcher):
    def __init__(self, items: List[FoodItem], model_name: str) -> None:
        self.items = items
        self.neural = NeuralMatcher(items, model_name)
        self.lex_texts = [
            FallbackMatcher._normalize(" ".join(item.all_names())) for item in items
        ]

    def match(self, text: str) -> Tuple[FoodItem, float]:
        normalized = FallbackMatcher._normalize(text)
        query = self.neural.model.encode([text], normalize_embeddings=True)
        scores = util.cos_sim(query, self.neural.embeddings)[0].cpu().numpy()
        scores = np.maximum(scores, 0)

        best_idx = 0
        best_score = 0.0
        for idx, item in enumerate(self.items):
            lex = FallbackMatcher._simple_similarity(normalized, self.lex_texts[idx])
            combined = (scores[idx] * 0.65) + (lex * 0.35)
            if combined > best_score:
                best_score = combined
                best_idx = idx

        return self.items[best_idx], float(best_score)


class OpenAICalorieEstimator:
    def __init__(self, api_key: str, model: str) -> None:
        if not _OPENAI_AVAILABLE:
            raise RuntimeError("openai package is not installed.")

        try:
            self.client = OpenAI(api_key=api_key, timeout=REMOTE_TIMEOUT_SECONDS)
        except TypeError:
            self.client = OpenAI(api_key=api_key)
        self.model = model
        self.last_error: Optional[str] = None
        self.system_prompt = build_calorie_system_prompt()

    def estimate(self, text: str) -> Optional[EstimateResult]:
        self.last_error = None
        raw = ""
        try:
            response = self.client.responses.create(
                model=self.model,
                input=[
                    {"role": "system", "content": self.system_prompt},
                    {"role": "user", "content": text},
                ],
                temperature=0,
                max_output_tokens=600,
                text={
                    "format": {
                        "type": "json_schema",
                        "name": "calorie_estimate",
                        "schema": LLM_CALORIE_SCHEMA,
                        "strict": True,
                    }
                },
            )
            raw = extract_response_text(response).strip()
        except Exception as exc:  # pragma: no cover - network errors
            self.last_error = str(exc)
            logger.warning("OpenAI responses API failed: %s", exc)

        if not raw:
            try:
                response = self.client.chat.completions.create(
                    model=self.model,
                    messages=[
                        {"role": "system", "content": self.system_prompt},
                        {"role": "user", "content": text},
                    ],
                    temperature=0,
                    response_format={"type": "json_object"},
                    max_tokens=600,
                )
                raw = (response.choices[0].message.content or "").strip()
            except Exception as exc:  # pragma: no cover - network errors
                extra = f" fallback failed: {exc}"
                self.last_error = f"{self.last_error or ''}{extra}".strip()
                logger.warning("OpenAI chat.completions failed: %s", exc)
                return None

        if not raw:
            self.last_error = "empty_response"
            logger.warning("OpenAI returned empty response.")
            return None

        payload = extract_json_payload(raw)
        if payload is None:
            self.last_error = "invalid_json"
            logger.warning("OpenAI returned non-JSON: %s", raw)
            return None

        return self._build_result(payload)

    def estimate_image(
        self, image_bytes: bytes, mime_type: str = "image/jpeg", caption: str = ""
    ) -> Optional[EstimateResult]:
        self.last_error = None
        raw = ""
        image_base64 = base64.b64encode(image_bytes).decode("ascii")
        data_url = f"data:{mime_type};base64,{image_base64}"
        image_prompt = build_image_calorie_prompt(caption)

        try:
            response = self.client.responses.create(
                model=self.model,
                input=[
                    {"role": "system", "content": self.system_prompt},
                    {
                        "role": "user",
                        "content": [
                            {"type": "input_text", "text": image_prompt},
                            {"type": "input_image", "image_url": data_url},
                        ],
                    },
                ],
                temperature=0,
                max_output_tokens=700,
                text={
                    "format": {
                        "type": "json_schema",
                        "name": "calorie_estimate_from_image",
                        "schema": LLM_CALORIE_SCHEMA,
                        "strict": True,
                    }
                },
            )
            raw = extract_response_text(response).strip()
        except Exception as exc:  # pragma: no cover - network errors
            self.last_error = str(exc)
            logger.warning("OpenAI image responses API failed: %s", exc)

        if not raw:
            try:
                response = self.client.chat.completions.create(
                    model=self.model,
                    messages=[
                        {"role": "system", "content": self.system_prompt},
                        {
                            "role": "user",
                            "content": [
                                {"type": "text", "text": image_prompt},
                                {"type": "image_url", "image_url": {"url": data_url}},
                            ],
                        },
                    ],
                    temperature=0,
                    response_format={"type": "json_object"},
                    max_tokens=700,
                )
                raw = (response.choices[0].message.content or "").strip()
            except Exception as exc:  # pragma: no cover - network errors
                extra = f" image fallback failed: {exc}"
                self.last_error = f"{self.last_error or ''}{extra}".strip()
                logger.warning("OpenAI image chat.completions failed: %s", exc)
                return None

        if not raw:
            self.last_error = "empty_response"
            logger.warning("OpenAI image endpoint returned empty response.")
            return None

        payload = extract_json_payload(raw)
        if payload is None:
            self.last_error = "invalid_json"
            logger.warning("OpenAI image endpoint returned non-JSON: %s", raw)
            return None

        return self._build_result(payload)

    def _build_result(self, payload: dict) -> EstimateResult:
        items_raw = payload.get("items", [])
        unclear_raw = payload.get("unclear", [])
        assumptions_raw = payload.get("assumptions", [])

        lines: List[str] = []
        unclear: List[str] = []
        assumptions: List[str] = []
        total_from_items = 0.0
        low_precision_items = 0

        if isinstance(items_raw, list):
            for entry in items_raw:
                if not isinstance(entry, dict):
                    continue
                name = str(entry.get("name") or "").strip()
                if not name:
                    continue
                calories = parse_numeric(entry.get("calories"))
                if calories is None:
                    continue
                quantity = parse_numeric(entry.get("quantity"))
                unit_value = entry.get("unit")
                unit_raw = str(unit_value).strip().lower() if unit_value else None
                unit_norm = normalize_unit(unit_raw) if unit_raw else None
                if quantity is None and not unit_norm and not unit_raw:
                    low_precision_items += 1
                line = format_llm_item_line(
                    name=name,
                    calories=calories,
                    quantity=quantity,
                    unit=unit_norm or unit_raw,
                )
                lines.append(line)
                total_from_items += calories

        if isinstance(unclear_raw, list):
            for entry in unclear_raw:
                label = str(entry).strip()
                if label:
                    unclear.append(label)

        if isinstance(assumptions_raw, list):
            for entry in assumptions_raw:
                text = str(entry).strip()
                if text:
                    assumptions.append(text)

        total_model = parse_numeric(payload.get("total_calories"))
        total = total_model if total_model is not None else total_from_items

        if not lines:
            return EstimateResult(
                total_calories=0,
                lines=[],
                unclear=unclear,
                error_message=(
                    "Не смог распознать продукты. "
                    "Попробуйте написать проще и указать порции."
                ),
                source="chatgpt",
            )

        warning_parts: List[str] = []
        if assumptions:
            warning_parts.append("Допущения: " + "; ".join(assumptions))

        # If model returns zero/very different total but items are parsed, trust item sum.
        if total_from_items > 0:
            if total <= 0:
                total = total_from_items
                warning_parts.append(
                    "Итог пересчитан по сумме позиций, так как общий total_calories был некорректен."
                )
            elif abs(total - total_from_items) / max(total_from_items, 1.0) > 0.35:
                total = total_from_items
                warning_parts.append(
                    "Итог скорректирован по сумме позиций из-за большого расхождения с общим total_calories."
                )

        if assumptions or unclear or low_precision_items > 0:
            warning_parts.append(
                "Для большей точности укажи вес/объем (например, 250 г, 330 мл), "
                "количество штук и добавки/соусы в подписи к фото."
            )

        warning = "; ".join(warning_parts) if warning_parts else None

        return EstimateResult(
            total_calories=total,
            lines=lines,
            unclear=unclear,
            warning=warning,
            source="chatgpt",
        )




def default_food_db_path() -> str:
    return str(Path(__file__).resolve().parent / "data" / "food_db.json")


class CalorieEstimator:
    def __init__(
        self,
        db_path: Optional[str],
        model_name: str,
        threshold: float = 0.45,
        use_neural: bool = True,
        ai_mode: str = "local",
        openai_api_key: str = "",
        openai_model: str = "gpt-4o-mini",
    ) -> None:
        self.items = load_food_db(db_path or default_food_db_path())
        self.items_by_id = {item.id: item for item in self.items}
        self.threshold = threshold
        self.ai_mode = ai_mode
        self.remote_requested = ai_mode != "local"
        self.remote_init_error: Optional[str] = None
        self.last_source = "local"
        self.last_remote_error: Optional[str] = None
        self.matcher = self._build_matcher(model_name, use_neural)
        self.remote_estimator = self._build_remote_estimator(
            ai_mode,
            openai_api_key,
            openai_model,
        )

    def _build_matcher(self, model_name: str, use_neural: bool) -> BaseMatcher:
        if not use_neural:
            logger.info("USE_NEURAL=0. Using fallback matcher only.")
            return FallbackMatcher(self.items)

        if _SENTENCE_TRANSFORMERS_AVAILABLE:
            try:
                matcher = HybridMatcher(self.items, model_name)
                logger.info("Loaded hybrid matcher with model: %s", model_name)
                return matcher
            except Exception as exc:  # pragma: no cover - runtime fallback
                logger.warning("Hybrid matcher failed to load (%s). Falling back.", exc)
                try:
                    matcher = NeuralMatcher(self.items, model_name)
                    logger.info("Loaded neural model: %s", model_name)
                    return matcher
                except Exception as inner_exc:
                    logger.warning("Neural model failed to load (%s). Falling back.", inner_exc)
        else:
            logger.warning("sentence-transformers not available. Using fallback matcher.")
        return FallbackMatcher(self.items)

    def _build_remote_estimator(
        self,
        ai_mode: str,
        openai_api_key: str,
        openai_model: str,
    ) -> Optional[object]:
        if ai_mode == "openai":
            try:
                estimator = OpenAICalorieEstimator(
                    api_key=openai_api_key,
                    model=openai_model,
                )
                logger.info("OpenAI calorie estimator enabled with model: %s", openai_model)
                return estimator
            except Exception as exc:
                self.remote_init_error = str(exc)
                logger.warning("Failed to init OpenAI estimator (%s).", exc)
                return None
        return None

    def estimate_details(self, text: str) -> EstimateResult:
        self.last_source = "local"
        self.last_remote_error = None
        if self.remote_estimator:
            result = self.remote_estimator.estimate(text)
            if result is not None:
                self.last_source = result.source
                return result
            self.last_remote_error = getattr(self.remote_estimator, "last_error", None)

        if self.remote_requested:
            reason = self.remote_init_error
            if self.remote_estimator is not None:
                reason = getattr(self.remote_estimator, "last_error", None)
            self.last_remote_error = reason
            details = f" Причина: {reason}" if reason else ""
            return EstimateResult(
                total_calories=0,
                lines=[],
                unclear=[],
                error_message=(
                    "OpenAI режим не смог рассчитать калории. "
                    "Локальный расчет отключен в этом режиме."
                ),
                warning=f"Проверьте ключ/модель OpenAI.{details}",
                source="local",
            )

        return self._estimate_from_text(text)

    def estimate(self, text: str) -> str:
        return self.format_result(self.estimate_details(text))

    def estimate_details_from_image(
        self, image_bytes: bytes, mime_type: str = "image/jpeg", caption: str = ""
    ) -> EstimateResult:
        self.last_source = "local"
        self.last_remote_error = None

        if self.remote_estimator and hasattr(self.remote_estimator, "estimate_image"):
            result = self.remote_estimator.estimate_image(
                image_bytes=image_bytes, mime_type=mime_type, caption=caption
            )
            if result is not None:
                self.last_source = result.source
                return result
            self.last_remote_error = getattr(self.remote_estimator, "last_error", None)
            reason = self.last_remote_error or "unknown_error"
            return EstimateResult(
                total_calories=0,
                lines=[],
                unclear=[],
                error_message=(
                    "Не удалось обработать фото через OpenAI. "
                    "Попробуйте еще раз или отправьте текстом."
                ),
                warning=f"Причина: {reason}",
                source="local",
            )

        if self.remote_requested:
            reason = self.remote_init_error or "remote_estimator_unavailable"
            self.last_remote_error = reason
            return EstimateResult(
                total_calories=0,
                lines=[],
                unclear=[],
                error_message=(
                    "Режим OpenAI недоступен, поэтому фото не обработано."
                ),
                warning=f"Причина: {reason}",
                source="local",
            )

        return EstimateResult(
            total_calories=0,
            lines=[],
            unclear=[],
            error_message=(
                "Оценка по фото доступна только в режиме OpenAI. "
                "Переключите режим: /mode openai"
            ),
            source="local",
        )

    def format_result(self, result: EstimateResult) -> str:
        source_label = "ChatGPT" if result.source == "chatgpt" else "локальная модель"
        if result.error_message:
            if result.warning:
                return f"{result.error_message}\n{result.warning}\nИсточник: {source_label}"
            return result.error_message

        lines = [f"🍽 Оценка всего: ~{round_calories(result.total_calories)} ккал", "Состав:"]
        lines.extend([f"• {line}" for line in result.lines])

        if result.unclear:
            lines.append(
                "Не удалось распознать: "
                f"{', '.join(result.unclear)}. Уточните эти позиции."
            )

        if result.warning:
            lines.append(result.warning)

        lines.append(f"Источник: {source_label}")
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
            size_multiplier = extract_size_multiplier(segment)
            cleaned = strip_quantity_units(segment)
            candidate_text = cleaned or segment

            item, score = self.matcher.match(candidate_text)
            if score < self.threshold:
                unclear.append(segment.strip())
                continue

            calories, unit_used = estimate_item_calories(
                item, qty, unit, size_multiplier=size_multiplier
            )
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
    for pattern, replacement in sorted(
        RU_TRANSLATIONS, key=lambda item: len(item[0]), reverse=True
    ):
        translated = re.sub(pattern, replacement, translated)
    return translated


def maybe_translate(text: str) -> str:
    if contains_cyrillic(text):
        return translate_russian_to_english(text)
    return text


def extract_quantity_and_unit(text: str) -> Tuple[Optional[float], Optional[str]]:
    lower = text.lower().replace("ё", "е")
    spaced = re.sub(r"(?<=\d)(?=[a-zа-я])", " ", lower)
    spaced = re.sub(r"(?<=[a-zа-я])(?=\d)", " ", spaced)
    qty = parse_fraction_number(spaced)

    if qty is None:
        qty = parse_word_number(spaced)

    unit = None
    normalized = re.sub(r"[.,]", " ", spaced)
    for word in UNIT_WORDS:
        if re.search(rf"\b{re.escape(word)}\b", normalized):
            unit = UNIT_MAP[word]
            break

    return qty, unit


def extract_size_multiplier(text: str) -> float:
    lowered = text.lower().replace("ё", "е")
    for pattern, value in SIZE_HINTS:
        if re.search(pattern, lowered):
            return value
    return 1.0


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
    item: FoodItem,
    qty: Optional[float],
    unit: Optional[str],
    size_multiplier: float = 1.0,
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
    if size_multiplier != 1.0:
        calories *= size_multiplier
    return calories, selected_unit


def display_name(item: FoodItem) -> str:
    return DISPLAY_NAME_RU.get(item.id, item.name)


def format_item_line(
    item: FoodItem, calories: float, qty: Optional[float], unit: str
) -> str:
    quantity = qty if qty is not None else 1.0
    qty_text = format_quantity_unit(quantity, unit)
    return f"{qty_text} {display_name(item)}: ~{round_calories(calories)} ккал"


def format_llm_item_line(
    name: str, calories: float, quantity: Optional[float], unit: Optional[str]
) -> str:
    qty_value = quantity
    unit_value = unit
    if unit_value and not qty_value:
        qty_value = 1.0

    if qty_value is not None:
        if unit_value:
            normalized = normalize_unit(unit_value)
            if normalized:
                qty_text = format_quantity_unit(qty_value, normalized)
            else:
                qty_text = f"{trim_float(qty_value)} {unit_value}"
            return f"{qty_text} {name}: ~{round_calories(calories)} ккал"
        return f"{trim_float(qty_value)} x {name}: ~{round_calories(calories)} ккал"

    return f"{name}: ~{round_calories(calories)} ккал"


def format_quantity_unit(quantity: float, unit: str) -> str:
    if unit in {"g", "kg", "oz", "ml", "l"}:
        return f"{trim_float(quantity)} {unit}"

    label = UNIT_LABELS_RU.get(unit, unit)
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
