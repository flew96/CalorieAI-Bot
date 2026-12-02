"""Дневник питания пользователя.

Данные хранятся в `context.user_data` (python-telegram-bot), который
сохраняется на диск через PicklePersistence. Здесь только чистые функции
над словарём — их легко тестировать.

Формат:
    {
        "goal": 2000 | None,
        "mode": "claude" | None,
        "next_id": 7,
        "days": {"2026-12-02": [ {id, time, title, calories, protein, fat, carbs}, ... ]},
    }
"""

from __future__ import annotations

from datetime import date, datetime, timedelta
from typing import Any

from .models import EstimateResult

KEEP_DAYS = 90
MAX_GOAL = 20000


def ensure(data: dict[str, Any]) -> dict[str, Any]:
    data.setdefault("goal", None)
    data.setdefault("mode", None)
    data.setdefault("next_id", 1)
    data.setdefault("days", {})
    return data


def _day_key(day: date) -> str:
    return day.isoformat()


def entries_for(data: dict[str, Any], day: date) -> list[dict[str, Any]]:
    return ensure(data)["days"].get(_day_key(day), [])


def day_total(data: dict[str, Any], day: date) -> float:
    return sum(entry["calories"] for entry in entries_for(data, day))


def day_macros(data: dict[str, Any], day: date) -> tuple[float, float, float] | None:
    entries = entries_for(data, day)
    # Показываем БЖУ, только если они известны для всех записей — иначе сумма вводит в заблуждение.
    if not entries or any(e.get("protein") is None for e in entries):
        return None
    return (
        sum(e["protein"] for e in entries),
        sum(e["fat"] for e in entries),
        sum(e["carbs"] for e in entries),
    )


def make_title(result: EstimateResult, limit: int = 60) -> str:
    title = ", ".join(item.name for item in result.items)
    return title if len(title) <= limit else title[: limit - 1].rstrip(", ") + "…"


def add_entry(data: dict[str, Any], result: EstimateResult, now: datetime) -> dict[str, Any]:
    data = ensure(data)
    macros = result.macros
    entry = {
        "id": data["next_id"],
        "time": now.strftime("%H:%M"),
        "title": make_title(result),
        "calories": round(result.total_calories, 1),
        "protein": round(macros[0], 1) if macros else None,
        "fat": round(macros[1], 1) if macros else None,
        "carbs": round(macros[2], 1) if macros else None,
    }
    data["next_id"] += 1
    data["days"].setdefault(_day_key(now.date()), []).append(entry)
    prune(data, now.date())
    return entry


def remove_entry(data: dict[str, Any], day: date, entry_id: int | None = None) -> dict[str, Any] | None:
    """Удаляет запись по id (или последнюю за день). Возвращает удалённую запись."""
    entries = ensure(data)["days"].get(_day_key(day))
    if not entries:
        return None
    if entry_id is None:
        return entries.pop()
    for index, entry in enumerate(entries):
        if entry["id"] == entry_id:
            return entries.pop(index)
    return None


def find_entry_day(data: dict[str, Any], entry_id: int) -> date | None:
    for key, entries in ensure(data)["days"].items():
        if any(entry["id"] == entry_id for entry in entries):
            return date.fromisoformat(key)
    return None


def clear_day(data: dict[str, Any], day: date) -> int:
    removed = ensure(data)["days"].pop(_day_key(day), [])
    return len(removed)


def week_totals(data: dict[str, Any], today: date, days: int = 7) -> list[tuple[date, float]]:
    return [
        (day, day_total(data, day)) for day in (today - timedelta(days=offset) for offset in range(days - 1, -1, -1))
    ]


def prune(data: dict[str, Any], today: date) -> None:
    cutoff = _day_key(today - timedelta(days=KEEP_DAYS))
    for key in [k for k in data["days"] if k < cutoff or not data["days"][k]]:
        del data["days"][key]


def parse_goal(raw: str) -> int | None:
    digits = "".join(ch for ch in raw if ch.isdigit())
    if not digits:
        return None
    value = int(digits)
    return value if 0 < value <= MAX_GOAL else None
