import asyncio
import logging
from datetime import date

from telegram import InlineKeyboardButton, InlineKeyboardMarkup, Update
from telegram.ext import (
    Application,
    ApplicationBuilder,
    CallbackQueryHandler,
    CommandHandler,
    ContextTypes,
    MessageHandler,
    filters,
)

from calorie_estimator import CalorieEstimator, round_calories
from config import load_config


def build_estimator(config, ai_mode: str) -> CalorieEstimator:
    return CalorieEstimator(
        db_path="food_db.json",
        model_name=config.model_name,
        threshold=config.similarity_threshold,
        use_neural=config.use_neural,
        ai_mode=ai_mode,
        openai_api_key=config.openai_api_key,
        openai_model=config.openai_model,
        gemini_model=config.gemini_model,
        anthropic_api_key=config.anthropic_api_key,
        anthropic_model=config.anthropic_model,
    )


def build_main_keyboard(ai_mode: str) -> InlineKeyboardMarkup:
    mode_labels = {
        "local": "⚡ Локальный",
        "openai": "🧠 OpenAI",
        "gemini": "✨ Gemini",
        "claude": "☁️ Claude",
    }
    mode_label = mode_labels.get(ai_mode, "⚡ Локальный")
    keyboard = [
        [
            InlineKeyboardButton("📊 Статус", callback_data="status"),
            InlineKeyboardButton("🎯 Цель", callback_data="goal_help"),
        ],
        [
            InlineKeyboardButton("🔄 Сброс", callback_data="reset"),
            InlineKeyboardButton(f"🧩 Режим: {mode_label}", callback_data="mode"),
        ],
    ]
    return InlineKeyboardMarkup(keyboard)


async def start_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    ai_mode = context.application.bot_data.get("ai_mode", "local")
    message = (
        "Привет! Я CalorieAI 🤖\n"
        "Напишите, что вы съели, и я оценю калории. 🍽️\n"
        "Пример: \"2 slices of pepperoni pizza and a small latte\".\n\n"
        "Команды:\n"
        "• /goal 2000 — установить дневную цель 🎯\n"
        "• /goal — показать текущую цель\n"
        "• /status — прогресс за сегодня 📊\n"
        "• /reset — сбросить дневной счетчик 🔄\n"
        "• /mode — выбрать режим ИИ 🧠\n\n"
        "Быстрые кнопки ниже 👇"
    )
    await update.message.reply_text(message, reply_markup=build_main_keyboard(ai_mode))


def _ensure_user_state(context: ContextTypes.DEFAULT_TYPE) -> dict:
    data = context.user_data
    if "goal" not in data:
        data["goal"] = None
    if "daily_total" not in data:
        data["daily_total"] = 0.0
    if "date" not in data:
        data["date"] = date.today().isoformat()
    return data


def _rollover_if_new_day(data: dict) -> None:
    today = date.today().isoformat()
    if data.get("date") != today:
        data["date"] = today
        data["daily_total"] = 0.0


def _format_progress(data: dict) -> str:
    goal = data.get("goal")
    if not goal:
        return ""
    total = round_calories(data.get("daily_total", 0.0))
    diff = goal - total
    if diff >= 0:
        return f"Прогресс: {total} / {goal} ккал (осталось {diff} ккал)"
    return f"Прогресс: {total} / {goal} ккал (перебор {abs(diff)} ккал)"


def _status_message(context: ContextTypes.DEFAULT_TYPE) -> str:
    data = _ensure_user_state(context)
    _rollover_if_new_day(data)
    total = round_calories(data.get("daily_total", 0.0))
    goal = data.get("goal")

    if goal:
        diff = goal - total
        if diff >= 0:
            return f"Сегодня: {total} / {goal} ккал. Осталось {diff} ккал. ✅"
        return f"Сегодня: {total} / {goal} ккал. Перебор {abs(diff)} ккал. ⚠️"

    return f"Сегодня: {total} ккал. Цель не задана. Установите: /goal 2000 🎯"


def _reset_state(context: ContextTypes.DEFAULT_TYPE) -> str:
    data = _ensure_user_state(context)
    data["daily_total"] = 0.0
    data["date"] = date.today().isoformat()
    return "Дневной счетчик сброшен 🔄"


def build_mode_keyboard(current: str) -> InlineKeyboardMarkup:
    local_label = "✅ Локальный" if current == "local" else "Локальный"
    openai_label = "✅ OpenAI" if current == "openai" else "OpenAI"
    gemini_label = "✅ Gemini" if current == "gemini" else "Gemini"
    claude_label = "✅ Claude" if current == "claude" else "Claude"
    keyboard = [
        [
            InlineKeyboardButton(local_label, callback_data="mode_local"),
            InlineKeyboardButton(openai_label, callback_data="mode_openai"),
        ],
        [
            InlineKeyboardButton(gemini_label, callback_data="mode_gemini"),
            InlineKeyboardButton(claude_label, callback_data="mode_claude"),
        ],
    ]
    return InlineKeyboardMarkup(keyboard)


def _mode_key_error(config, mode: str) -> str:
    if mode == "openai" and not config.openai_api_key:
        return "Для режима OpenAI нужен ключ. Добавьте OPENAI_API_KEY в .env"
    if mode == "gemini" and not config.gemini_api_key:
        return "Для режима Gemini нужен ключ. Добавьте GEMINI_API_KEY в .env"
    if mode == "claude" and not config.anthropic_api_key:
        return "Для режима Claude нужен ключ. Добавьте ANTHROPIC_API_KEY в .env"
    return ""


async def goal_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not update.message:
        return

    data = _ensure_user_state(context)
    _rollover_if_new_day(data)

    if not context.args:
        current = data.get("goal")
        if current:
            await update.message.reply_text(
                f"Текущая цель: {current} ккал/день 🎯"
            )
        else:
            await update.message.reply_text(
                "Цель не задана. Используйте: /goal 2000 🎯"
            )
        return

    raw_value = context.args[0]
    try:
        value = int(raw_value)
    except ValueError:
        await update.message.reply_text("Введите число, например: /goal 2000")
        return

    if value <= 0:
        await update.message.reply_text("Цель должна быть больше 0.")
        return

    data["goal"] = value
    await update.message.reply_text(
        f"Цель установлена: {value} ккал/день 🎯"
    )


async def status_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not update.message:
        return

    await update.message.reply_text(_status_message(context))


async def reset_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not update.message:
        return

    await update.message.reply_text(_reset_state(context))


async def mode_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not update.message:
        return

    config = context.application.bot_data["config"]
    current = context.application.bot_data.get("ai_mode", "local")

    if not context.args:
        message = (
            f"Текущий режим: {current}.\n"
            "Используйте: /mode local | openai | gemini | claude"
        )
        await update.message.reply_text(
            message, reply_markup=build_mode_keyboard(current)
        )
        return

    requested = context.args[0].strip().lower()
    if requested not in {"local", "openai", "gemini", "claude"}:
        await update.message.reply_text(
            "Режим может быть только local, openai, gemini или claude."
        )
        return

    error = _mode_key_error(config, requested)
    if error:
        await update.message.reply_text(error)
        return

    context.application.bot_data["ai_mode"] = requested
    context.application.bot_data["estimator"] = build_estimator(config, requested)
    await update.message.reply_text(
        f"Режим переключен на {requested} ✅",
        reply_markup=build_main_keyboard(requested),
    )


async def handle_text(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not update.message or not update.message.text:
        return

    estimator: CalorieEstimator = context.application.bot_data["estimator"]
    result = estimator.estimate_details(update.message.text)
    response = estimator.format_result(result)

    if result.has_matches:
        data = _ensure_user_state(context)
        _rollover_if_new_day(data)
        data["daily_total"] += result.total_calories
        progress = _format_progress(data)
        if progress:
            response = f"{response}\n{progress}"

    ai_mode = context.application.bot_data.get("ai_mode", "local")
    await update.message.reply_text(response, reply_markup=build_main_keyboard(ai_mode))


async def handle_callback(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    query = update.callback_query
    if not query:
        return
    if not query.message:
        return

    await query.answer()
    data = query.data or ""

    if data == "status":
        ai_mode = context.application.bot_data.get("ai_mode", "local")
        await query.message.reply_text(
            _status_message(context), reply_markup=build_main_keyboard(ai_mode)
        )
    elif data == "reset":
        ai_mode = context.application.bot_data.get("ai_mode", "local")
        await query.message.reply_text(
            _reset_state(context), reply_markup=build_main_keyboard(ai_mode)
        )
    elif data == "goal_help":
        ai_mode = context.application.bot_data.get("ai_mode", "local")
        await query.message.reply_text(
            "Установите цель так: /goal 2000 🎯",
            reply_markup=build_main_keyboard(ai_mode),
        )
    elif data == "mode":
        current = context.application.bot_data.get("ai_mode", "local")
        await query.message.reply_text(
            f"Выберите режим (сейчас {current}):",
            reply_markup=build_mode_keyboard(current),
        )
    elif data in {"mode_local", "mode_openai", "mode_gemini", "mode_claude"}:
        requested_map = {
            "mode_local": "local",
            "mode_openai": "openai",
            "mode_gemini": "gemini",
            "mode_claude": "claude",
        }
        requested = requested_map[data]
        config = context.application.bot_data["config"]
        error = _mode_key_error(config, requested)
        if error:
            await query.message.reply_text(
                error,
                reply_markup=build_main_keyboard("local"),
            )
            return
        context.application.bot_data["ai_mode"] = requested
        context.application.bot_data["estimator"] = build_estimator(config, requested)
        await query.message.reply_text(
            f"Режим переключен на {requested} ✅",
            reply_markup=build_main_keyboard(requested),
        )
    else:
        await query.message.reply_text("Неизвестное действие.")


async def on_error(update: object, context: ContextTypes.DEFAULT_TYPE) -> None:
    logging.exception("Unhandled error: %s", context.error)


def build_app() -> Application:
    config = load_config()
    estimator = build_estimator(config, config.ai_mode)

    app = ApplicationBuilder().token(config.telegram_token).build()
    app.bot_data["config"] = config
    app.bot_data["estimator"] = estimator
    app.bot_data["ai_mode"] = config.ai_mode

    app.add_handler(CommandHandler("start", start_command))
    app.add_handler(CommandHandler("goal", goal_command))
    app.add_handler(CommandHandler("status", status_command))
    app.add_handler(CommandHandler("reset", reset_command))
    app.add_handler(CommandHandler("mode", mode_command))
    app.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, handle_text))
    app.add_handler(CallbackQueryHandler(handle_callback))
    app.add_error_handler(on_error)

    return app


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )

    try:
        asyncio.get_running_loop()
    except RuntimeError:
        asyncio.set_event_loop(asyncio.new_event_loop())

    app = build_app()
    logging.info("CalorieAI Bot is starting...")
    app.run_polling()


if __name__ == "__main__":
    main()
