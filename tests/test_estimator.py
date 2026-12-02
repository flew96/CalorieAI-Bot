import pytest

from calorieai_bot.estimator import (
    LocalEstimator,
    extract_quantity_and_unit,
    split_food_items,
    stem,
)


@pytest.fixture(scope="module")
def estimator():
    return LocalEstimator()


def names(result):
    return [item.name for item in result.items]


def test_split_items():
    assert split_food_items("пицца, латте и банан") == ["пицца", "латте", "банан"]
    assert split_food_items("mac and cheese and a banana") == ["mac and cheese", "a banana"]


@pytest.mark.parametrize(
    ("text", "qty", "unit"),
    [
        ("200г гречки", 200, "g"),
        ("2 кусочка пиццы", 2, "piece"),
        ("полтора стакана кефира", 1.5, "cup"),
        ("1/2 cup rice", 0.5, "cup"),
        ("2 ст. л. сметаны", 2, "tbsp"),
        ("банан", None, None),
    ],
)
def test_quantity_and_unit(text, qty, unit):
    assert extract_quantity_and_unit(text) == (qty, unit)


def test_stem_handles_cases():
    assert stem("пиццы") == stem("пицца")
    assert stem("гречки") == stem("гречка")


def test_russian_phrase(estimator):
    result = estimator.estimate("2 кусочка пиццы и маленький латте")
    assert names(result) == ["пицца (сырная)", "латте"]
    assert result.total_calories == pytest.approx(2 * 285 + 190 * 0.8)


def test_grams(estimator):
    result = estimator.estimate("200 г гречки")
    assert result.items[0].calories == pytest.approx(220)
    assert result.items[0].amount == "200 г"


def test_dish_with_and_split_by_with(estimator):
    assert names(estimator.estimate("кофе с молоком")) == ["капучино"]
    assert names(estimator.estimate("гречка с курицей")) == ["гречка (готовая)", "куриная грудка"]


def test_unknown_goes_to_unclear(estimator):
    result = estimator.estimate("асфальт и банан")
    assert names(result) == ["банан"]
    assert result.unclear == ["асфальт"]


def test_nothing_recognised(estimator):
    result = estimator.estimate("привет как дела")
    assert not result.has_items
    assert result.error
