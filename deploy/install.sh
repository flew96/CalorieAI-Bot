#!/usr/bin/env bash
# Установка и обновление CalorieAI-Bot на сервере Ubuntu/Debian.
#
# Первая установка (спросит токены), от root:
#   curl -fsSL https://raw.githubusercontent.com/flew96/CalorieAI-Bot/main/deploy/install.sh -o install.sh
#   bash install.sh
#
# Обновление до свежей версии из main — те же команды: настройки и дневники сохраняются.
#
# Что делает скрипт:
#   - ставит git, python3, venv;
#   - кладёт код в /opt/calorieai-bot, зависимости — в отдельный venv;
#   - хранит настройки в /etc/calorieai-bot/bot.env (только root и сервис могут читать);
#   - хранит дневники пользователей в /var/lib/calorieai-bot;
#   - запускает бота как systemd-сервис от отдельного пользователя с автоперезапуском;
#   - ограничивает размер системных логов, чтобы не забить маленький диск.
set -euo pipefail

REPO_URL="${REPO_URL:-https://github.com/flew96/CalorieAI-Bot.git}"
BRANCH="${BRANCH:-main}"
APP_DIR="/opt/calorieai-bot"
DATA_DIR="/var/lib/calorieai-bot"
CONF_DIR="/etc/calorieai-bot"
ENV_FILE="$CONF_DIR/bot.env"
SERVICE="calorieai-bot"
APP_USER="calorieai"

log() { printf '\n\033[1;32m==> %s\033[0m\n' "$*"; }
warn() { printf '\033[1;33m[!] %s\033[0m\n' "$*"; }
die() {
    printf '\033[1;31m[x] %s\033[0m\n' "$*" >&2
    exit 1
}

# Читает ответ с терминала даже при запуске через `curl ... | bash`.
ask() {
    local prompt="$1" secret="${2:-}" answer="" tty=/dev/stdin
    if [ ! -t 0 ]; then
        [ -r /dev/tty ] || die "Нет терминала для ввода. Запустите так: bash install.sh"
        tty=/dev/tty
    fi
    if [ -n "$secret" ]; then
        read -r -s -p "$prompt" answer <"$tty"
        echo >&2
    else
        read -r -p "$prompt" answer <"$tty"
    fi
    # убираем случайные пробелы/переводы строк при вставке
    printf '%s' "$answer" | tr -d '[:space:]'
}

[ "$(id -u)" -eq 0 ] || die "Запустите от root: sudo bash install.sh"
command -v apt-get >/dev/null || die "Скрипт рассчитан на Ubuntu/Debian (apt)."

# ---------------------------------------------------------------- пакеты
log "Устанавливаю системные пакеты"
export DEBIAN_FRONTEND=noninteractive
# На свежем сервере apt может быть занят автообновлениями — ждём до 10 минут.
APT_OPTS=(-o DPkg::Lock::Timeout=600)
apt-get "${APT_OPTS[@]}" update -qq
apt-get "${APT_OPTS[@]}" install -y -qq git curl ca-certificates python3 python3-venv >/dev/null

python3 -c 'import sys; sys.exit(sys.version_info < (3, 10))' ||
    die "Нужен Python 3.10+, а в системе $(python3 -V). Используйте Ubuntu 24.04/26.04 или Debian 12+."

# ---------------------------------------------------------------- пользователь
if ! id -u "$APP_USER" >/dev/null 2>&1; then
    log "Создаю системного пользователя $APP_USER"
    useradd --system --no-create-home --home-dir "$DATA_DIR" --shell /usr/sbin/nologin "$APP_USER"
fi
install -d -o "$APP_USER" -g "$APP_USER" -m 750 "$DATA_DIR"

# ---------------------------------------------------------------- код
if [ -d "$APP_DIR/.git" ]; then
    log "Обновляю код ($BRANCH)"
    git -C "$APP_DIR" fetch --quiet --depth 1 origin "$BRANCH"
    git -C "$APP_DIR" reset --quiet --hard FETCH_HEAD
else
    log "Скачиваю код в $APP_DIR"
    rm -rf "$APP_DIR"
    git clone --quiet --depth 1 --branch "$BRANCH" "$REPO_URL" "$APP_DIR"
fi
echo "Версия: $(git -C "$APP_DIR" log -1 --format='%h %s')"

log "Ставлю зависимости Python"
python3 -m venv "$APP_DIR/.venv"
"$APP_DIR/.venv/bin/pip" install --quiet --upgrade pip
"$APP_DIR/.venv/bin/pip" install --quiet --no-cache-dir -r "$APP_DIR/requirements.txt"

# ---------------------------------------------------------------- настройки
install -d -m 750 -g "$APP_USER" "$CONF_DIR"
if [ ! -f "$ENV_FILE" ]; then
    log "Первичная настройка"
    TOKEN="${TELEGRAM_BOT_TOKEN:-}"
    while [ -z "$TOKEN" ]; do
        TOKEN="$(ask 'Токен бота от @BotFather: ' secret)"
    done
    OPENAI_KEY="${OPENAI_API_KEY-__ask__}"
    if [ "$OPENAI_KEY" = "__ask__" ]; then
        OPENAI_KEY="$(ask 'Ключ OpenAI (Enter — пропустить, будет только локальная база): ' secret)"
    fi
    ADMIN="${ADMIN_IDS-__ask__}"
    if [ "$ADMIN" = "__ask__" ]; then
        ADMIN="$(ask 'Ваш Telegram ID для /debug (можно узнать у @userinfobot, Enter — пропустить): ')"
    fi
    if ! printf '%s' "$ADMIN" | grep -Eq '^[0-9, ]*$'; then
        warn "Telegram ID должен состоять из цифр — пропускаю, /debug будет доступна всем."
        ADMIN=""
    fi

    umask 027
    cat >"$ENV_FILE" <<EOF
# Настройки CalorieAI-Bot. После изменения: systemctl restart $SERVICE
TELEGRAM_BOT_TOKEN=$TOKEN
OPENAI_API_KEY=$OPENAI_KEY
OPENAI_MODEL=gpt-6.1-terra
AI_MODE=auto
TIMEZONE=Europe/Moscow
DATA_DIR=$DATA_DIR
ADMIN_IDS=$ADMIN
EOF
    chown root:"$APP_USER" "$ENV_FILE"
    chmod 640 "$ENV_FILE"
    echo "Настройки сохранены в $ENV_FILE"
else
    log "Настройки уже есть ($ENV_FILE) — оставляю как есть"
fi

# ---------------------------------------------------------------- проверка ключей
env_value() { { grep -E "^$1=" "$ENV_FILE" || true; } | tail -n1 | cut -d= -f2-; }

log "Проверяю токены"
TOKEN="$(env_value TELEGRAM_BOT_TOKEN)"
if BOT_INFO="$(curl -fsS --max-time 15 "https://api.telegram.org/bot${TOKEN}/getMe" 2>/dev/null)"; then
    echo "Telegram: OK, бот @$(printf '%s' "$BOT_INFO" | sed -n 's/.*"username":"\([^"]*\)".*/\1/p')"
else
    warn "Telegram отклонил токен или недоступен. Проверьте TELEGRAM_BOT_TOKEN в $ENV_FILE"
fi

OPENAI_KEY="$(env_value OPENAI_API_KEY)"
MODEL="$(env_value OPENAI_MODEL)"
MODEL="${MODEL:-gpt-6.1-terra}"
if [ -n "$OPENAI_KEY" ]; then
    CODE="$(curl -sS -o /dev/null -w '%{http_code}' --max-time 15 \
        -H "Authorization: Bearer $OPENAI_KEY" "https://api.openai.com/v1/models/$MODEL" || true)"
    case "$CODE" in
        200) echo "OpenAI: OK, модель $MODEL доступна" ;;
        401) warn "OpenAI: неверный ключ (401). Исправьте OPENAI_API_KEY в $ENV_FILE" ;;
        403) warn "OpenAI: доступ запрещён (403) — возможно, регион сервера не поддерживается" ;;
        404) warn "OpenAI: модель $MODEL не найдена (404). Укажите другую в OPENAI_MODEL, например gpt-6-luna" ;;
        *) warn "OpenAI: не удалось проверить (HTTP $CODE)" ;;
    esac
fi

# ---------------------------------------------------------------- логи
install -d /etc/systemd/journald.conf.d
cat >/etc/systemd/journald.conf.d/calorieai-size.conf <<'EOF'
[Journal]
SystemMaxUse=200M
EOF
systemctl restart systemd-journald

# ---------------------------------------------------------------- systemd
log "Настраиваю systemd-сервис $SERVICE"
cat >"/etc/systemd/system/$SERVICE.service" <<EOF
[Unit]
Description=CalorieAI Telegram bot
After=network-online.target
Wants=network-online.target
StartLimitIntervalSec=0

[Service]
Type=simple
User=$APP_USER
Group=$APP_USER
WorkingDirectory=$APP_DIR
EnvironmentFile=$ENV_FILE
Environment=PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
ExecStart=$APP_DIR/.venv/bin/python main.py
Restart=always
RestartSec=10

# Изоляция: сервис может писать только в каталог с данными.
NoNewPrivileges=true
ProtectSystem=strict
ProtectHome=true
PrivateTmp=true
ReadWritePaths=$DATA_DIR
MemoryMax=600M

[Install]
WantedBy=multi-user.target
EOF

systemctl daemon-reload
systemctl enable --quiet "$SERVICE"
systemctl restart "$SERVICE"

sleep 5
if systemctl is-active --quiet "$SERVICE"; then
    log "Готово! Бот запущен."
else
    warn "Сервис не запустился. Последние строки лога:"
    journalctl -u "$SERVICE" -n 30 --no-pager || true
    exit 1
fi

cat <<EOF

Полезные команды:
  journalctl -u $SERVICE -f    — логи в реальном времени
  systemctl restart $SERVICE   — перезапуск
  systemctl status $SERVICE    — статус
  nano $ENV_FILE  — настройки (после правки — restart)

Обновление до свежей версии — скачайте и запустите install.sh ещё раз.
Если бот ещё запущен на Railway — остановите его там: один токен
не может работать в двух местах одновременно.
EOF
