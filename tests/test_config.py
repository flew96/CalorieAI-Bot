import pytest

from calorieai_bot import config as cfg


@pytest.fixture
def env(monkeypatch):
    for key in [
        "AI_MODE",
        "OPENAI_API_KEY",
        "OPENAI_MODEL",
        "TIMEZONE",
        "ADMIN_IDS",
        "USE_NEURAL",
        "SIMILARITY_THRESHOLD",
    ]:
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "123:abc")
    return monkeypatch


def test_auto_mode(env):
    assert cfg.load_config().ai_mode == "local"
    env.setenv("OPENAI_API_KEY", "sk")
    c = cfg.load_config()
    assert c.ai_mode == "openai"
    assert c.openai_model == "gpt-6.1-terra"
    env.setenv("OPENAI_MODEL", "gpt-6-luna")
    assert cfg.load_config().openai_model == "gpt-6-luna"


def test_claude_mode_removed(env):
    env.setenv("AI_MODE", "claude")
    with pytest.raises(RuntimeError):
        cfg.load_config()


def test_explicit_mode_requires_key(env):
    env.setenv("AI_MODE", "chatgpt")
    with pytest.raises(RuntimeError):
        cfg.load_config()
    env.setenv("OPENAI_API_KEY", "sk")
    assert cfg.load_config().ai_mode == "openai"


def test_admin_ids_and_timezone(env):
    env.setenv("ADMIN_IDS", "1, 2;3")
    env.setenv("TIMEZONE", "Asia/Yerevan")
    c = cfg.load_config()
    assert c.admin_ids == {1, 2, 3}
    assert c.tz.key == "Asia/Yerevan"
    env.setenv("TIMEZONE", "Mars/Olympus")
    with pytest.raises(RuntimeError):
        cfg.load_config()


def test_missing_token(env):
    env.delenv("TELEGRAM_BOT_TOKEN")
    with pytest.raises(RuntimeError):
        cfg.load_config()
