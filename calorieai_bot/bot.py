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
from telegram.request import HTTPXRequest
from telegram.error import NetworkError, RetryAfter, TimedOut

from .estimator import CalorieEstimator, default_food_db_path, round_calories
from .config import load_config


WELCOME_TEXT = (
    "Привет! Я CalorieAI.\n"
    "Помогаю быстро оценить калории по тексту или фото.\n\n"
    "Что можно отправлять:\n"
    "• Текст: \"2 кусочка пиццы и маленький латте\"\n"
    "• Фото блюда (работает в режиме OpenAI)\n\n"
    "Базовые команды:\n"
    "• /goal 2000 — цель на день\n"
    "• /status — прогресс за сегодня\n"
    "• /mode — выбор режима (local/openai)\n"
    "• /ping — проверка, что бот в сети\n"
    "• /help — как пользоваться\n"
)

ABOUT_TEXT = (
    "CalorieAI — Telegram-бот для оценки калорий.\n"
    "Режим local: локальный матчинг по базе продуктов.\n"
    "Режим openai: ChatGPT считает калории сам (текст и фото).\n"
    "Все значения являются оценкой и могут отличаться от фактических."
)

HELP_TEXT = (
    "Как пользоваться:\n"
    "1. Отправьте описание еды или фото блюда.\n"
    "2. Получите расчет по позициям и общий итог.\n"
    "3. Установите дневную цель: /goal 2000.\n"
    "4. Проверяйте прогресс: /status.\n\n"
    "Подсказка: если отправляете фото, используйте режим /mode openai.\n"
    "Техническая проверка: /ping."
)


def build_estimator(config, ai_mode: str) -> CalorieEstimator:
    return CalorieEstimator(
        db_path=default_food_db_path(),
        model_name=config.model_name,
        threshold=config.similarity_threshold,
        use_neural=config.use_neural,
        ai_mode=ai_mode,
        openai_api_key=config.openai_api_key,
        openai_model=config.openai_model,
    )


def build_main_keyboard(ai_mode: str) -> InlineKeyboardMarkup:
    mode_labels = {
        "local": "⚡ Локальный",
        "openai": "🧠 OpenAI",
    }
    mode_label = mode_labels.get(ai_mode, "⚡ Локальный")
    keyboard = [
        [
            InlineKeyboardButton("❓ Помощь", callback_data="help"),
            InlineKeyboardButton("ℹ️ О боте", callback_data="about"),
        ],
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


def _mask_secret(value: str) -> str:
    if not value:
        return "не задан"
    if len(value) <= 8:
        return f"{value[0]}***"
    return f"{value[:4]}...{value[-4:]}"


async def safe_reply_text(message, text: str, reply_markup=None) -> None:
    if message is None:
        return
    for attempt in range(2):
        try:
            await message.reply_text(text, reply_markup=reply_markup)
            return
        except RetryAfter as exc:
            await asyncio.sleep(exc.retry_after + 1)
        except (TimedOut, NetworkError) as exc:
            if attempt == 0:
                await asyncio.sleep(1.0)
                continue
            logging.warning("Telegram send failed: %s", exc)
            return


async def start_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    ai_mode = context.application.bot_data.get("ai_mode", "local")
    await safe_reply_text(
        update.message, WELCOME_TEXT, reply_markup=build_main_keyboard(ai_mode)
    )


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
    keyboard = [
        [
            InlineKeyboardButton(local_label, callback_data="mode_local"),
            InlineKeyboardButton(openai_label, callback_data="mode_openai"),
        ],
    ]
    return InlineKeyboardMarkup(keyboard)


def _mode_key_error(config, mode: str) -> str:
    if mode == "openai" and not config.openai_api_key:
        return "Для режима OpenAI нужен ключ. Добавьте OPENAI_API_KEY в .env"
    return ""


async def goal_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not update.message:
        return

    data = _ensure_user_state(context)
    _rollover_if_new_day(data)

    if not context.args:
        current = data.get("goal")
        if current:
            await safe_reply_text(
                update.message,
                f"Текущая цель: {current} ккал/день 🎯",
            )
        else:
            await safe_reply_text(
                update.message,
                "Цель не задана. Используйте: /goal 2000 🎯",
            )
        return

    raw_value = context.args[0]
    try:
        value = int(raw_value)
    except ValueError:
        await safe_reply_text(update.message, "Введите число, например: /goal 2000")
        return

    if value <= 0:
        await safe_reply_text(update.message, "Цель должна быть больше 0.")
        return

    data["goal"] = value
    await safe_reply_text(
        update.message,
        f"Цель установлена: {value} ккал/день 🎯",
    )


async def status_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not update.message:
        return

    await safe_reply_text(update.message, _status_message(context))


async def reset_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not update.message:
        return

    await safe_reply_text(update.message, _reset_state(context))


async def mode_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not update.message:
        return

    config = context.application.bot_data["config"]
    current = context.application.bot_data.get("ai_mode", "local")

    if not context.args:
        message = (
            f"Текущий режим: {current}.\n"
            "Используйте: /mode local | openai"
        )
        await safe_reply_text(
            update.message,
            message,
            reply_markup=build_mode_keyboard(current),
        )
        return

    requested = context.args[0].strip().lower()
    aliases = {
        "chatgpt": "openai",
        "gpt": "openai",
    }
    requested = aliases.get(requested, requested)
    if requested not in {"local", "openai"}:
        await safe_reply_text(
            update.message,
            "Режим может быть только local или openai.",
        )
        return

    error = _mode_key_error(config, requested)
    if error:
        await safe_reply_text(update.message, error)
        return

    context.application.bot_data["ai_mode"] = requested
    context.application.bot_data["estimator"] = build_estimator(config, requested)
    await safe_reply_text(
        update.message,
        f"Режим переключен на {requested} ✅",
        reply_markup=build_main_keyboard(requested),
    )


async def debug_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not update.message:
        return

    config = context.application.bot_data["config"]
    estimator: CalorieEstimator = context.application.bot_data["estimator"]
    ai_mode = context.application.bot_data.get("ai_mode", "local")

    lines = [
        "Диагностика:",
        f"Режим ИИ: {ai_mode}",
        f"OPENAI_MODEL: {config.openai_model}",
        f"OPENAI_API_KEY: {_mask_secret(config.openai_api_key)}",
        f"Remote estimator: {'готов' if estimator.remote_estimator else 'нет'}",
        f"Remote init error: {estimator.remote_init_error or '-'}",
        f"Последний источник: {estimator.last_source}",
        f"Последняя ошибка OpenAI: {estimator.last_remote_error or '-'}",
        f"USE_NEURAL: {int(config.use_neural)}",
        f"MODEL_NAME: {config.model_name}",
    ]
    await safe_reply_text(update.message, "\n".join(lines))


async def help_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not update.message:
        return
    ai_mode = context.application.bot_data.get("ai_mode", "local")
    await safe_reply_text(update.message, HELP_TEXT, reply_markup=build_main_keyboard(ai_mode))


async def about_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not update.message:
        return
    ai_mode = context.application.bot_data.get("ai_mode", "local")
    await safe_reply_text(update.message, ABOUT_TEXT, reply_markup=build_main_keyboard(ai_mode))


async def ping_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not update.message:
        return
    ai_mode = context.application.bot_data.get("ai_mode", "local")
    await safe_reply_text(
        update.message,
        f"Бот в сети. Режим: {ai_mode}.",
        reply_markup=build_main_keyboard(ai_mode),
    )


async def handle_text(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not update.message or not update.message.text:
        return

    estimator: CalorieEstimator = context.application.bot_data["estimator"]
    try:
        await update.message.chat.send_action("typing")
    except Exception:
        pass
    try:
        result = await asyncio.wait_for(
            asyncio.to_thread(estimator.estimate_details, update.message.text),
            timeout=60,
        )
    except asyncio.TimeoutError:
        await safe_reply_text(
            update.message,
            "Ответ занял слишком много времени. Попробуйте еще раз или сократите сообщение.",
        )
        return
    response = estimator.format_result(result)

    if result.has_matches:
        data = _ensure_user_state(context)
        _rollover_if_new_day(data)
        data["daily_total"] += result.total_calories
        progress = _format_progress(data)
        if progress:
            response = f"{response}\n{progress}"

    ai_mode = context.application.bot_data.get("ai_mode", "local")
    await safe_reply_text(
        update.message,
        response,
        reply_markup=build_main_keyboard(ai_mode),
    )


async def handle_photo(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not update.message:
        return

    estimator: CalorieEstimator = context.application.bot_data["estimator"]
    ai_mode = context.application.bot_data.get("ai_mode", "local")
    caption = update.message.caption or ""
    image_bytes = None
    mime_type = "image/jpeg"

    try:
        await update.message.chat.send_action("typing")
    except Exception:
        pass

    try:
        if update.message.photo:
            photo = update.message.photo[-1]
            tg_file = await photo.get_file()
            image_bytes = bytes(await tg_file.download_as_bytearray())
            mime_type = "image/jpeg"
        elif update.message.document and (update.message.document.mime_type or "").startswith("image/"):
            tg_file = await update.message.document.get_file()
            image_bytes = bytes(await tg_file.download_as_bytearray())
            mime_type = update.message.document.mime_type or "image/jpeg"
    except Exception as exc:
        logging.warning("Image download failed: %s", exc)
        await safe_reply_text(
            update.message,
            "Не удалось скачать изображение. Отправьте фото еще раз.",
            reply_markup=build_main_keyboard(ai_mode),
        )
        return

    if not image_bytes:
        await safe_reply_text(
            update.message,
            "Я не получил изображение. Отправьте фото блюда.",
            reply_markup=build_main_keyboard(ai_mode),
        )
        return

    try:
        result = await asyncio.wait_for(
            asyncio.to_thread(
                estimator.estimate_details_from_image,
                image_bytes,
                mime_type,
                caption,
            ),
            timeout=90,
        )
    except asyncio.TimeoutError:
        await safe_reply_text(
            update.message,
            "Обработка фото заняла слишком много времени. Попробуйте еще раз.",
            reply_markup=build_main_keyboard(ai_mode),
        )
        return

    response = estimator.format_result(result)
    if result.has_matches:
        data = _ensure_user_state(context)
        _rollover_if_new_day(data)
        data["daily_total"] += result.total_calories
        progress = _format_progress(data)
        if progress:
            response = f"{response}\n{progress}"

    await safe_reply_text(
        update.message,
        response,
        reply_markup=build_main_keyboard(ai_mode),
    )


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
        await safe_reply_text(
            query.message,
            _status_message(context),
            reply_markup=build_main_keyboard(ai_mode),
        )
    elif data == "reset":
        ai_mode = context.application.bot_data.get("ai_mode", "local")
        await safe_reply_text(
            query.message,
            _reset_state(context),
            reply_markup=build_main_keyboard(ai_mode),
        )
    elif data == "goal_help":
        ai_mode = context.application.bot_data.get("ai_mode", "local")
        await safe_reply_text(
            query.message,
            "Установите цель так: /goal 2000 🎯",
            reply_markup=build_main_keyboard(ai_mode),
        )
    elif data == "help":
        ai_mode = context.application.bot_data.get("ai_mode", "local")
        await safe_reply_text(
            query.message,
            HELP_TEXT,
            reply_markup=build_main_keyboard(ai_mode),
        )
    elif data == "about":
        ai_mode = context.application.bot_data.get("ai_mode", "local")
        await safe_reply_text(
            query.message,
            ABOUT_TEXT,
            reply_markup=build_main_keyboard(ai_mode),
        )
    elif data == "mode":
        current = context.application.bot_data.get("ai_mode", "local")
        await safe_reply_text(
            query.message,
            f"Выберите режим (сейчас {current}):",
            reply_markup=build_mode_keyboard(current),
        )
    elif data in {"mode_local", "mode_openai"}:
        requested_map = {
            "mode_local": "local",
            "mode_openai": "openai",
        }
        requested = requested_map[data]
        config = context.application.bot_data["config"]
        error = _mode_key_error(config, requested)
        if error:
            await safe_reply_text(
                query.message,
                error,
                reply_markup=build_main_keyboard("local"),
            )
            return
        context.application.bot_data["ai_mode"] = requested
        context.application.bot_data["estimator"] = build_estimator(config, requested)
        await safe_reply_text(
            query.message,
            f"Режим переключен на {requested} ✅",
            reply_markup=build_main_keyboard(requested),
        )
    else:
        await safe_reply_text(query.message, "Неизвестное действие.")


async def on_error(update: object, context: ContextTypes.DEFAULT_TYPE) -> None:
    if isinstance(context.error, TimedOut):
        logging.warning("Telegram API timed out.")
        return
    if isinstance(context.error, NetworkError):
        logging.warning("Telegram network error: %s", context.error)
        return
    logging.exception("Unhandled error: %s", context.error)


def build_app() -> Application:
    config = load_config()
    estimator = build_estimator(config, config.ai_mode)

    request = HTTPXRequest(
        connect_timeout=20,
        read_timeout=60,
        write_timeout=60,
        pool_timeout=20,
    )
    app = ApplicationBuilder().token(config.telegram_token).request(request).build()
    app.bot_data["config"] = config
    app.bot_data["estimator"] = estimator
    app.bot_data["ai_mode"] = config.ai_mode

    app.add_handler(CommandHandler("start", start_command))
    app.add_handler(CommandHandler("goal", goal_command))
    app.add_handler(CommandHandler("status", status_command))
    app.add_handler(CommandHandler("reset", reset_command))
    app.add_handler(CommandHandler("mode", mode_command))
    app.add_handler(CommandHandler("debug", debug_command))
    app.add_handler(CommandHandler("help", help_command))
    app.add_handler(CommandHandler("about", about_command))
    app.add_handler(CommandHandler("ping", ping_command))
    app.add_handler(MessageHandler(filters.PHOTO, handle_photo))
    app.add_handler(MessageHandler(filters.Document.IMAGE, handle_photo))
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
    config = app.bot_data["config"]
    ai_mode = app.bot_data.get("ai_mode", "local")
    active_model = config.openai_model if ai_mode == "openai" else config.model_name
    logging.info("CalorieAI Bot is starting... mode=%s model=%s", ai_mode, active_model)
    app.run_polling()


if __name__ == "__main__":
    main()
