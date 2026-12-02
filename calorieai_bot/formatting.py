"""Тексты ответов бота (Telegram HTML)."""

from __future__ import annotations

from datetime import date
from html import escape
from typing import Any

from . import diary
from .models import EstimateResult, round_calories

WEEKDAYS = ["Пн", "Вт", "Ср", "Чт", "Пт", "Сб", "Вс"]


def kcal(value: float) -> str:
    return f"{round_calories(value):,}".replace(",", " ") + " ккал"


def macros_line(macros: tuple[float, float, float] | None) -> str:
    if not macros:
        return ""
    protein, fat, carbs = macros
    return f"Б {protein:.0f} г · Ж {fat:.0f} г · У {carbs:.0f} г"


def progress_bar(value: float, goal: int, width: int = 10) -> str:
    ratio = value / goal if goal else 0
    filled = min(width, round(ratio * width))
    return "▓" * filled + "░" * (width - filled)


def progress_line(total: float, goal: int | None) -> str:
    if not goal:
        return f"📊 Сегодня: <b>{kcal(total)}</b>"
    left = goal - round_calories(total)
    tail = f"осталось {kcal(left)}" if left >= 0 else f"⚠️ перебор {kcal(-left)}"
    return f"📊 Сегодня: <b>{kcal(total)}</b> из {kcal(goal)} — {tail}\n{progress_bar(total, goal)}"


def format_result(result: EstimateResult) -> str:
    if not result.has_items:
        lines = [f"🤔 {escape(result.error or 'Не удалось оценить.')}"]
        if result.unclear:
            lines.append(f"<i>{escape('; '.join(result.unclear))}</i>")
        return "\n".join(lines)

    lines = [f"🍽 <b>~{kcal(result.total_calories)}</b>"]
    macros = macros_line(result.macros)
    if macros:
        lines.append(macros)
    lines.append("")
    for item in result.items:
        amount = f", {escape(item.amount)}" if item.amount else ""
        lines.append(f"• {escape(item.name)}{amount} — {kcal(item.calories)}")

    if result.unclear:
        lines.append(f"\n❔ Не распознал: {escape(', '.join(result.unclear))}")
    if result.assumptions:
        lines.append(f"\n<i>💡 {escape('; '.join(result.assumptions))}</i>")
    if result.notice:
        lines.append(f"\n<i>ℹ️ {escape(result.notice)}</i>")
    return "\n".join(lines)


def format_today(data: dict[str, Any], today: date) -> str:
    entries = diary.entries_for(data, today)
    goal = data.get("goal")
    if not entries:
        text = "📭 Сегодня записей пока нет.\nНапишите, что съели, или пришлите фото блюда."
        if not goal:
            text += "\n\n🎯 Цель не задана: /goal 2000"
        return text

    lines = [f"<b>📅 Сегодня, {today.strftime('%d.%m')}</b>", ""]
    for entry in entries:
        lines.append(f"<code>{entry['time']}</code> {escape(entry['title'])} — {kcal(entry['calories'])}")
    lines.append("")
    lines.append(progress_line(diary.day_total(data, today), goal))
    macros = macros_line(diary.day_macros(data, today))
    if macros:
        lines.append(macros)
    if not goal:
        lines.append("\n🎯 Задайте дневную цель: /goal 2000")
    return "\n".join(lines)


def format_week(data: dict[str, Any], today: date) -> str:
    totals = diary.week_totals(data, today)
    goal = data.get("goal")
    peak = max([total for _, total in totals] + [goal or 0, 1])
    lines = ["<b>📈 Последние 7 дней</b>", ""]
    for day, total in totals:
        bar = progress_bar(total, int(peak), width=8)
        mark = ""
        if goal and total:
            mark = " ✅" if total <= goal else " ⚠️"
        label = f"{WEEKDAYS[day.weekday()]} {day.strftime('%d.%m')}"
        lines.append(f"<code>{label} {bar}</code> {kcal(total) if total else '—'}{mark}")

    active = [total for _, total in totals if total > 0]
    if active:
        avg = sum(active) / len(active)
        lines.append("")
        lines.append(f"Среднее за дни с записями: <b>{kcal(avg)}</b>")
        if goal:
            lines.append(f"Цель: {kcal(goal)}")
    return "\n".join(lines)
