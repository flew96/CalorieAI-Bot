from datetime import date, datetime

from calorieai_bot import diary
from calorieai_bot.formatting import format_result, format_today, format_week
from calorieai_bot.models import EstimateResult, FoodEntry

NOW = datetime(2026, 12, 2, 13, 5)


def result(cal=500, macros=True):
    extra = {"protein": 20, "fat": 10, "carbs": 60} if macros else {}
    return EstimateResult(items=[FoodEntry(name="плов <b>", calories=cal, amount="300 г", **extra)], source="claude")


def test_add_remove_and_totals():
    data = {}
    first = diary.add_entry(data, result(500), NOW)
    second = diary.add_entry(data, result(300), NOW)
    assert diary.day_total(data, NOW.date()) == 800
    assert diary.day_macros(data, NOW.date()) == (40, 20, 120)

    assert diary.remove_entry(data, NOW.date(), first["id"])["calories"] == 500
    assert diary.remove_entry(data, NOW.date(), first["id"]) is None
    assert diary.find_entry_day(data, second["id"]) == NOW.date()
    assert diary.remove_entry(data, NOW.date())["id"] == second["id"]
    assert diary.day_total(data, NOW.date()) == 0


def test_week_and_prune():
    data = {}
    diary.add_entry(data, result(1000), datetime(2026, 11, 30, 9, 0))
    diary.add_entry(data, result(100), datetime(2026, 1, 1, 9, 0))
    diary.add_entry(data, result(200), NOW)
    totals = dict(diary.week_totals(data, NOW.date()))
    assert totals[date(2026, 11, 30)] == 1000
    assert totals[NOW.date()] == 200
    assert "2026-01-01" not in data["days"]


def test_parse_goal():
    assert diary.parse_goal("2000") == 2000
    assert diary.parse_goal("2 000 ккал") == 2000
    assert diary.parse_goal("0") is None
    assert diary.parse_goal("abc") is None
    assert diary.parse_goal("999999") is None


def test_formatting_escapes_html():
    text = format_result(result())
    assert "&lt;b&gt;" in text and "500 ккал" in text and "Б 20 г" in text

    data = {"goal": 2000}
    diary.add_entry(data, result(1500), NOW)
    today_text = format_today(data, NOW.date())
    assert "осталось 500 ккал" in today_text
    assert "13:05" in today_text
    assert "1 500 ккал" in format_week(data, NOW.date())


def test_error_result_formatting():
    text = format_result(EstimateResult.failure("Нет еды", unclear=["камень"]))
    assert "Нет еды" in text and "камень" in text


def test_day_macros_hidden_when_partial():
    data = {}
    diary.add_entry(data, result(500), NOW)
    diary.add_entry(data, result(200, macros=False), NOW)
    assert diary.day_macros(data, NOW.date()) is None
