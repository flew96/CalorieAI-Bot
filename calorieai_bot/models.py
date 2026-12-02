"""Общие структуры данных для результатов оценки."""

from __future__ import annotations

from dataclasses import dataclass, field

SOURCE_LABELS = {
    "local": "локальная база",
    "openai": "OpenAI",
    "claude": "Claude",
}


@dataclass(frozen=True)
class FoodEntry:
    name: str
    calories: float
    amount: str | None = None
    protein: float | None = None
    fat: float | None = None
    carbs: float | None = None

    @property
    def has_macros(self) -> bool:
        return None not in (self.protein, self.fat, self.carbs)


@dataclass(frozen=True)
class EstimateResult:
    items: list[FoodEntry] = field(default_factory=list)
    unclear: list[str] = field(default_factory=list)
    assumptions: list[str] = field(default_factory=list)
    source: str = "local"
    model: str | None = None
    error: str | None = None
    notice: str | None = None

    @property
    def has_items(self) -> bool:
        return bool(self.items) and self.error is None

    @property
    def total_calories(self) -> float:
        return sum(item.calories for item in self.items)

    @property
    def macros(self) -> tuple[float, float, float] | None:
        """Сумма Б/Ж/У, если она известна для всех позиций."""
        if not self.items or not all(item.has_macros for item in self.items):
            return None
        return (
            sum(item.protein for item in self.items),  # type: ignore[misc]
            sum(item.fat for item in self.items),  # type: ignore[misc]
            sum(item.carbs for item in self.items),  # type: ignore[misc]
        )

    @property
    def source_label(self) -> str:
        return SOURCE_LABELS.get(self.source, self.source)

    @classmethod
    def failure(cls, message: str, source: str = "local", unclear: list[str] | None = None) -> EstimateResult:
        return cls(error=message, source=source, unclear=unclear or [])


def round_calories(value: float) -> int:
    """Округление до 5 ккал — точнее всё равно не бывает."""
    if value <= 0:
        return 0
    return int(5 * round(value / 5))


def trim_float(value: float) -> str:
    if float(value).is_integer():
        return str(int(value))
    return f"{value:.2f}".rstrip("0").rstrip(".")
