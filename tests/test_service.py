import asyncio
from pathlib import Path

from calorieai_bot.config import Config
from calorieai_bot.llm import ProviderError
from calorieai_bot.models import EstimateResult, FoodEntry
from calorieai_bot.service import CalorieService


class FakeProvider:
    def __init__(self, mode, fail=False):
        self.mode = mode
        self.model = f"{mode}-model"
        self.fail = fail
        self.calls = []

    async def estimate_text(self, text):
        self.calls.append(text)
        if self.fail:
            raise ProviderError("boom")
        return EstimateResult(items=[FoodEntry(name="x", calories=100)], source=self.mode)

    async def estimate_image(self, image, mime_type, caption=""):
        self.calls.append(caption)
        if self.fail:
            raise ProviderError("boom")
        return EstimateResult(items=[FoodEntry(name="фото", calories=300)], source=self.mode)


def make_service(providers, ai_mode="local"):
    config = Config(telegram_token="t", ai_mode=ai_mode, data_dir=Path("/tmp"))
    return CalorieService(config, providers=providers)


def run(coro):
    return asyncio.run(coro)


def test_mode_resolution():
    service = make_service({"openai": FakeProvider("openai")}, ai_mode="openai")
    assert service.modes == ["local", "openai"]
    assert service.resolve_mode(None) == "openai"
    assert service.resolve_mode("claude") == "openai"  # устаревший режим из сохранённых данных
    assert service.resolve_mode("local") == "local"
    assert service.image_mode("local") == "openai"


def test_provider_used_for_text():
    provider = FakeProvider("openai")
    service = make_service({"openai": provider})
    result = run(service.estimate_text("что угодно", "openai"))
    assert result.source == "openai" and provider.calls == ["что угодно"]


def test_falls_back_to_local_on_error():
    service = make_service({"openai": FakeProvider("openai", fail=True)})
    result = run(service.estimate_text("банан", "openai"))
    assert result.source == "local" and result.has_items and result.notice
    assert "openai" in service.last_errors


def test_failure_when_nothing_works():
    service = make_service({"openai": FakeProvider("openai", fail=True)})
    result = run(service.estimate_text("асфальт", "openai"))
    assert not result.has_items


def test_photo_without_providers():
    service = make_service({})
    result = run(service.estimate_image(b"x", "image/jpeg", "", None))
    assert not result.has_items and "OPENAI_API_KEY" in result.error


def test_photo_in_local_mode_uses_ai():
    service = make_service({"openai": FakeProvider("openai")})
    result = run(service.estimate_image(b"x", "image/jpeg", "подпись", "local"))
    assert result.source == "openai"
