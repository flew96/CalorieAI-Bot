"""Telegram-бот CalorieAI."""

from __future__ import annotations

import asyncio
import logging
from datetime import date, datetime
from html import escape

from telegram import BotCommand, InlineKeyboardButton, InlineKeyboardMarkup, Message, Update
from telegram.constants import ChatAction, ParseMode
from telegram.error import BadRequest, NetworkError, RetryAfter, TimedOut
from telegram.ext import (
    Application,
    ApplicationBuilder,
    CallbackQueryHandler,
    CommandHandler,
    ContextTypes,
    Defaults,
    MessageHandler,
    PersistenceInput,
    PicklePersistence,
    filters,
)

from . import __version__, diary
from .config import Config, load_config, normalize_mode
from .formatting import format_result, format_today, format_week, kcal, progress_line
from .service import MODE_TITLES, CalorieService

logger = logging.getLogger(__name__)

MAX_TEXT_LENGTH = 1500
MAX_DOCUMENT_BYTES = 10 * 1024 * 1024
TEXT_TIMEOUT = 90
PHOTO_TIMEOUT = 120
GOAL_PRESETS = (1500, 1800, 2000, 2500)

HELP_TEXT = (
    "<b>Как пользоваться</b>\n\n"
    "1. Напишите, что съели, в свободной форме:\n"
    "   <i>«2 куска пиццы и латте»</i>, <i>«200 г гречки с курицей»</i>\n"
    "2. Или пришлите фото блюда — можно с подписью «половину не доел».\n"
    "3. Я посчитаю калории и БЖУ и добавлю всё в дневник за сегодня.\n\n"
    "<b>Команды</b>\n"
    "/today — дневник за сегодня\n"
    "/week — статистика за 7 дней\n"
    "/undo — удалить последнюю запись\n"
    "/goal 2000 — дневная цель\n"
    "/mode — выбрать ИИ-модель\n"
    "/reset — очистить сегодняшний день\n\n"
    "Чем точнее описание (вес, объём, количество), тем точнее оценка."
)


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #


def get_config(context: ContextTypes.DEFAULT_TYPE) -> Config:
    return context.application.bot_data["config"]


def get_service(context: ContextTypes.DEFAULT_TYPE) -> CalorieService:
    return context.application.bot_data["service"]


def user_state(context: ContextTypes.DEFAULT_TYPE) -> dict:
    return diary.ensure(context.user_data)  # type: ignore[arg-type]


def now(context: ContextTypes.DEFAULT_TYPE) -> datetime:
    return datetime.now(get_config(context).tz)


def today(context: ContextTypes.DEFAULT_TYPE) -> date:
    return now(context).date()


def current_mode(context: ContextTypes.DEFAULT_TYPE) -> str:
    return get_service(context).resolve_mode(user_state(context).get("mode"))


def main_keyboard() -> InlineKeyboardMarkup:
    return InlineKeyboardMarkup(
        [
            [
                InlineKeyboardButton("📊 Сегодня", callback_data="today"),
                InlineKeyboardButton("📈 Неделя", callback_data="week"),
            ],
            [
                InlineKeyboardButton("🎯 Цель", callback_data="goal"),
                InlineKeyboardButton("⚙️ Модель", callback_data="mode"),
            ],
            [InlineKeyboardButton("❓ Помощь", callback_data="help")],
        ]
    )


def entry_keyboard(entry_id: int) -> InlineKeyboardMarkup:
    return InlineKeyboardMarkup(
        [
            [
                InlineKeyboardButton("↩️ Не учитывать", callback_data=f"del:{entry_id}"),
                InlineKeyboardButton("📊 Сегодня", callback_data="today"),
            ]
        ]
    )


def mode_keyboard(service: CalorieService, current: str) -> InlineKeyboardMarkup:
    rows = []
    for mode in service.modes:
        mark = "✅ " if mode == current else ""
        title = f"{mark}{MODE_TITLES[mode]} · {service.model_for(mode)}"
        rows.append([InlineKeyboardButton(title, callback_data=f"mode:{mode}")])
    return InlineKeyboardMarkup(rows)


def goal_keyboard() -> InlineKeyboardMarkup:
    presets = [InlineKeyboardButton(str(v), callback_data=f"goal:{v}") for v in GOAL_PRESETS]
    return InlineKeyboardMarkup([presets, [InlineKeyboardButton("Без цели", callback_data="goal:0")]])


async def reply(message: Message | None, text: str, reply_markup=None) -> None:
    if message is None:
        return
    for attempt in range(3):
        try:
            await message.reply_text(text, reply_markup=reply_markup)
            return
        except RetryAfter as exc:
            delay = exc.retry_after
            seconds = delay.total_seconds() if hasattr(delay, "total_seconds") else float(delay)
            await asyncio.sleep(seconds + 1)
        except (TimedOut, NetworkError) as exc:
            if attempt == 2:
                logger.warning("Не удалось отправить сообщение: %s", exc)
                return
            await asyncio.sleep(1 + attempt)


async def typing(message: Message) -> None:
    try:
        await message.chat.send_action(ChatAction.TYPING)
    except Exception:  # индикатор «печатает» не критичен
        pass


class _Busy:
    """Не даём одному пользователю запускать несколько ИИ-запросов параллельно."""

    def __init__(self, context: ContextTypes.DEFAULT_TYPE, user_id: int) -> None:
        self.busy: set[int] = context.application.bot_data.setdefault("busy_users", set())
        self.user_id = user_id
        self.acquired = False

    def __enter__(self) -> bool:
        if self.user_id in self.busy:
            return False
        self.busy.add(self.user_id)
        self.acquired = True
        return True

    def __exit__(self, *exc) -> None:
        if self.acquired:
            self.busy.discard(self.user_id)


async def record_and_reply(update: Update, context: ContextTypes.DEFAULT_TYPE, result) -> None:
    text = format_result(result)
    markup = None
    if result.has_items:
        data = user_state(context)
        entry = diary.add_entry(data, result, now(context))
        text += "\n\n" + progress_line(diary.day_total(data, today(context)), data.get("goal"))
        markup = entry_keyboard(entry["id"])
    await reply(update.effective_message, text, reply_markup=markup)


# --------------------------------------------------------------------------- #
# commands
# --------------------------------------------------------------------------- #


async def start_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    user = update.effective_user
    name = escape(user.first_name) if user and user.first_name else "привет"
    mode = current_mode(context)
    text = (
        f"👋 {name}! Я <b>CalorieAI</b> — считаю калории и БЖУ по описанию или фото еды.\n\n"
        "Просто напишите, что съели:\n"
        "<i>«овсянка на молоке, банан и кофе с молоком»</i>\n"
        "или пришлите фото тарелки 📸\n\n"
        f"Сейчас работаю через: <b>{MODE_TITLES[mode]}</b>\n"
        "Задайте цель на день — /goal 2000"
    )
    await reply(update.effective_message, text, reply_markup=main_keyboard())


async def help_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    await reply(update.effective_message, HELP_TEXT, reply_markup=main_keyboard())


async def about_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    service = get_service(context)
    mode = current_mode(context)
    text = (
        f"<b>CalorieAI</b> v{__version__}\n\n"
        f"Модель: {MODE_TITLES[mode]} · <code>{escape(service.model_for(mode))}</code>\n"
        "Все значения — оценка: реальные порции и рецепты отличаются. "
        "Бот не заменяет консультацию врача или диетолога."
    )
    await reply(update.effective_message, text)


async def ping_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    await reply(update.effective_message, f"🟢 На связи. Модель: {MODE_TITLES[current_mode(context)]}")


async def today_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    await reply(
        update.effective_message, format_today(user_state(context), today(context)), reply_markup=main_keyboard()
    )


async def week_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    await reply(update.effective_message, format_week(user_state(context), today(context)))


async def undo_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    data = user_state(context)
    removed = diary.remove_entry(data, today(context))
    if not removed:
        await reply(update.effective_message, "Сегодня удалять нечего.")
        return
    total = diary.day_total(data, today(context))
    await reply(
        update.effective_message,
        f"↩️ Удалил: {escape(removed['title'])} ({kcal(removed['calories'])})\n\n{progress_line(total, data.get('goal'))}",
    )


async def reset_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    keyboard = InlineKeyboardMarkup(
        [
            [
                InlineKeyboardButton("🗑 Да, очистить", callback_data="reset:yes"),
                InlineKeyboardButton("Отмена", callback_data="reset:no"),
            ]
        ]
    )
    await reply(update.effective_message, "Очистить все записи за сегодня?", reply_markup=keyboard)


async def goal_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    data = user_state(context)
    if not context.args:
        current = data.get("goal")
        text = f"🎯 Текущая цель: <b>{kcal(current)}</b> в день." if current else "🎯 Цель не задана."
        await reply(
            update.effective_message, text + "\nВыберите или отправьте /goal 1800", reply_markup=goal_keyboard()
        )
        return
    goal = diary.parse_goal(" ".join(context.args))
    if goal is None:
        await reply(update.effective_message, f"Укажите число от 1 до {diary.MAX_GOAL}, например: /goal 2000")
        return
    data["goal"] = goal
    await reply(update.effective_message, f"🎯 Цель установлена: <b>{kcal(goal)}</b> в день.")


async def mode_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    service = get_service(context)
    if context.args:
        requested = normalize_mode(context.args[0])
        if requested not in service.modes:
            available = ", ".join(service.modes)
            await reply(update.effective_message, f"Режим недоступен. Доступные: {available}")
            return
        user_state(context)["mode"] = requested
        await reply(update.effective_message, f"✅ Теперь считаю через {MODE_TITLES[requested]}")
        return
    await reply(
        update.effective_message, mode_text(service), reply_markup=mode_keyboard(service, current_mode(context))
    )


def mode_text(service: CalorieService) -> str:
    text = "<b>Выберите модель</b>\n\n⚡ Локальная база — мгновенно и бесплатно, но только типовые продукты."
    if "openai" in service.modes or "claude" in service.modes:
        text += "\n🧠/✳️ ИИ — понимает любые блюда и фото, считает БЖУ."
    else:
        text += "\n\nДобавьте OPENAI_API_KEY или ANTHROPIC_API_KEY, чтобы включить ИИ и распознавание фото."
    return text


async def debug_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    config = get_config(context)
    user = update.effective_user
    if config.admin_ids and (user is None or user.id not in config.admin_ids):
        return
    service = get_service(context)
    lines = [
        "<b>Диагностика</b>",
        f"Версия: {__version__}",
        f"Режим по умолчанию: {config.ai_mode}",
        f"Ваш режим: {current_mode(context)}",
        f"Доступные режимы: {', '.join(service.modes)}",
        f"OpenAI: {escape(config.openai_model) if config.openai_api_key else 'ключ не задан'}",
        f"Claude: {escape(config.anthropic_model) if config.anthropic_api_key else 'ключ не задан'}",
        f"Локальный матчер: {escape(service.local.matcher_name)}",
        f"Часовой пояс: {config.timezone}",
    ]
    for mode, error in service.last_errors.items():
        lines.append(f"Последняя ошибка {mode}: <code>{escape(error)}</code>")
    await reply(update.effective_message, "\n".join(lines))


# --------------------------------------------------------------------------- #
# messages
# --------------------------------------------------------------------------- #


async def handle_text(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    message = update.effective_message
    if message is None or not message.text or update.effective_user is None:
        return
    text = message.text.strip()
    if len(text) > MAX_TEXT_LENGTH:
        await reply(message, f"Слишком длинное сообщение. Уложитесь в {MAX_TEXT_LENGTH} символов.")
        return

    with _Busy(context, update.effective_user.id) as free:
        if not free:
            await reply(message, "⏳ Ещё считаю предыдущее сообщение, секунду…")
            return
        await typing(message)
        try:
            result = await asyncio.wait_for(
                get_service(context).estimate_text(text, user_state(context).get("mode")), timeout=TEXT_TIMEOUT
            )
        except asyncio.TimeoutError:
            await reply(message, "⌛ Ответ занял слишком много времени. Попробуйте ещё раз.")
            return
    await record_and_reply(update, context, result)


async def handle_photo(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    message = update.effective_message
    if message is None or update.effective_user is None:
        return

    if message.photo:
        file_ref, mime_type = message.photo[-1], "image/jpeg"
    elif message.document and (message.document.mime_type or "").startswith("image/"):
        if (message.document.file_size or 0) > MAX_DOCUMENT_BYTES:
            await reply(message, "Файл слишком большой. Отправьте изображение как фото.")
            return
        file_ref, mime_type = message.document, message.document.mime_type or "image/jpeg"
    else:
        return

    with _Busy(context, update.effective_user.id) as free:
        if not free:
            await reply(message, "⏳ Ещё считаю предыдущее сообщение, секунду…")
            return
        await typing(message)
        try:
            tg_file = await file_ref.get_file()
            image = bytes(await tg_file.download_as_bytearray())
        except Exception as exc:
            logger.warning("Не удалось скачать изображение: %s", exc)
            await reply(message, "Не удалось скачать изображение. Отправьте фото ещё раз.")
            return

        try:
            result = await asyncio.wait_for(
                get_service(context).estimate_image(
                    image, mime_type, message.caption or "", user_state(context).get("mode")
                ),
                timeout=PHOTO_TIMEOUT,
            )
        except asyncio.TimeoutError:
            await reply(message, "⌛ Обработка фото заняла слишком много времени. Попробуйте ещё раз.")
            return
    await record_and_reply(update, context, result)


# --------------------------------------------------------------------------- #
# callbacks
# --------------------------------------------------------------------------- #


async def handle_callback(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    query = update.callback_query
    if query is None or query.message is None:
        return
    action, _, arg = (query.data or "").partition(":")
    data = user_state(context)
    service = get_service(context)

    async def edit(text: str, markup=None) -> None:
        try:
            await query.edit_message_text(text, reply_markup=markup)
        except BadRequest as exc:  # «message is not modified» и т.п.
            if "not modified" not in str(exc).lower():
                raise

    if action == "today":
        await query.answer()
        await reply(query.message, format_today(data, today(context)))
    elif action == "week":
        await query.answer()
        await reply(query.message, format_week(data, today(context)))
    elif action == "help":
        await query.answer()
        await reply(query.message, HELP_TEXT)
    elif action == "goal" and not arg:
        await query.answer()
        current = data.get("goal")
        text = f"🎯 Текущая цель: <b>{kcal(current)}</b>." if current else "🎯 Цель не задана."
        await reply(query.message, text + "\nВыберите или отправьте /goal 1800", reply_markup=goal_keyboard())
    elif action == "goal":
        value = int(arg) if arg.isdigit() else 0
        data["goal"] = value or None
        await query.answer("Готово")
        await edit(f"🎯 Цель: <b>{kcal(value)}</b> в день." if value else "🎯 Цель отключена.")
    elif action == "mode" and not arg:
        await query.answer()
        await reply(query.message, mode_text(service), reply_markup=mode_keyboard(service, current_mode(context)))
    elif action == "mode":
        if arg not in service.modes:
            await query.answer("Этот режим недоступен", show_alert=True)
            return
        data["mode"] = arg
        await query.answer(f"Выбрано: {MODE_TITLES[arg]}")
        await edit(mode_text(service), mode_keyboard(service, arg))
    elif action == "del":
        entry_id = int(arg) if arg.isdigit() else -1
        day = diary.find_entry_day(data, entry_id)
        removed = diary.remove_entry(data, day, entry_id) if day else None
        if not removed:
            await query.answer("Запись уже удалена")
            return
        await query.answer("Удалено из дневника")
        try:
            await query.edit_message_reply_markup(reply_markup=None)
        except BadRequest:
            pass
        total = diary.day_total(data, today(context))
        await reply(
            query.message,
            f"↩️ Не учитываю: {escape(removed['title'])} ({kcal(removed['calories'])})\n\n"
            f"{progress_line(total, data.get('goal'))}",
        )
    elif action == "reset":
        if arg == "yes":
            count = diary.clear_day(data, today(context))
            await query.answer("Очищено")
            await edit(f"🗑 Удалено записей за сегодня: {count}")
        else:
            await query.answer("Отменено")
            await edit("Ок, ничего не удаляю.")
    else:
        await query.answer("Кнопка устарела")


# --------------------------------------------------------------------------- #
# app
# --------------------------------------------------------------------------- #


async def on_error(update: object, context: ContextTypes.DEFAULT_TYPE) -> None:
    if isinstance(context.error, (TimedOut, NetworkError)):
        logger.warning("Сетевая ошибка Telegram: %s", context.error)
        return
    logger.error("Необработанная ошибка", exc_info=context.error)
    if isinstance(update, Update) and update.effective_message:
        await reply(update.effective_message, "😵 Что-то пошло не так. Попробуйте ещё раз.")


async def post_init(app: Application) -> None:
    await app.bot.set_my_commands(
        [
            BotCommand("today", "Дневник за сегодня"),
            BotCommand("week", "Статистика за неделю"),
            BotCommand("undo", "Удалить последнюю запись"),
            BotCommand("goal", "Дневная цель по калориям"),
            BotCommand("mode", "Выбрать ИИ-модель"),
            BotCommand("reset", "Очистить сегодняшний день"),
            BotCommand("help", "Как пользоваться"),
        ]
    )


def build_app(config: Config | None = None) -> Application:
    config = config or load_config()
    config.data_dir.mkdir(parents=True, exist_ok=True)

    persistence = PicklePersistence(
        filepath=config.data_dir / "bot_state.pickle",
        store_data=PersistenceInput(bot_data=False, chat_data=False, user_data=True, callback_data=False),
        update_interval=30,
    )
    app = (
        ApplicationBuilder()
        .token(config.telegram_token)
        .defaults(Defaults(parse_mode=ParseMode.HTML, tzinfo=config.tz))
        .persistence(persistence)
        .concurrent_updates(True)
        .connect_timeout(20)
        .read_timeout(60)
        .write_timeout(60)
        .pool_timeout(20)
        .post_init(post_init)
        .build()
    )
    app.bot_data["config"] = config
    app.bot_data["service"] = CalorieService(config)

    commands = {
        "start": start_command,
        "help": help_command,
        "about": about_command,
        "ping": ping_command,
        "today": today_command,
        "status": today_command,  # совместимость со старой командой
        "week": week_command,
        "undo": undo_command,
        "reset": reset_command,
        "goal": goal_command,
        "mode": mode_command,
        "debug": debug_command,
    }
    for name, handler in commands.items():
        app.add_handler(CommandHandler(name, handler))
    app.add_handler(MessageHandler(filters.PHOTO | filters.Document.IMAGE, handle_photo))
    app.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, handle_text))
    app.add_handler(CallbackQueryHandler(handle_callback))
    app.add_error_handler(on_error)
    return app


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("httpx2").setLevel(logging.WARNING)

    app = build_app()
    config: Config = app.bot_data["config"]
    service: CalorieService = app.bot_data["service"]
    logger.info(
        "CalorieAI v%s запускается: режим=%s, модель=%s, доступно=%s",
        __version__,
        config.ai_mode,
        service.model_for(service.resolve_mode(None)),
        ", ".join(service.modes),
    )
    app.run_polling(allowed_updates=Update.ALL_TYPES, drop_pending_updates=False)


if __name__ == "__main__":
    main()
