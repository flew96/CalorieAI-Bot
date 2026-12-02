import pytest

from calorieai_bot.llm import CALORIE_SCHEMA, ProviderError, parse_json_text, parse_payload


def test_parse_payload_sums_items_and_macros():
    payload = {
        "items": [
            {"name": "пицца", "amount": "2 куска", "calories": 570, "protein_g": 24, "fat_g": 20, "carbs_g": 70},
            {"name": "латте", "amount": None, "calories": "150", "protein_g": 8, "fat_g": 6, "carbs_g": 12},
            {"name": "", "calories": 100},
            {"name": "мусор", "calories": None},
        ],
        "unclear": ["что-то"],
        "assumptions": ["a", "b", "c", "d"],
    }
    result = parse_payload(payload, "openai", "m")
    assert result.has_items
    assert result.total_calories == 720
    assert result.macros == (32, 26, 82)
    assert result.items[1].amount is None
    assert len(result.assumptions) == 3


def test_parse_payload_empty_is_error():
    result = parse_payload({"items": [], "unclear": ["камень"], "assumptions": []}, "openai", "m")
    assert not result.has_items
    assert result.unclear == ["камень"]


def test_macros_missing_for_some_item():
    payload = {"items": [{"name": "a", "calories": 10, "protein_g": None, "fat_g": 1, "carbs_g": 1}]}
    assert parse_payload(payload, "openai", "m").macros is None


def test_parse_json_text():
    assert parse_json_text('{"items": []}') == {"items": []}
    assert parse_json_text('```json\n{"items": []}\n```') == {"items": []}
    with pytest.raises(ProviderError):
        parse_json_text("")
    with pytest.raises(ProviderError):
        parse_json_text("not json")


def test_schema_is_strict():
    item = CALORIE_SCHEMA["properties"]["items"]["items"]
    assert set(item["required"]) == set(item["properties"])
    assert item["additionalProperties"] is False


@pytest.mark.parametrize(
    ("model", "reasoning"),
    [("gpt-6.1-terra", True), ("gpt-6-luna", True), ("gpt-5.4-mini", True), ("o4-mini", True), ("gpt-4o-mini", False)],
)
def test_reasoning_detection(model, reasoning):
    from calorieai_bot.llm import OpenAIProvider

    assert OpenAIProvider("sk-test", model)._use_reasoning is reasoning
