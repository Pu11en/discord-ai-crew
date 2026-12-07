#!/bin/bash
# Restart a user service only after its local ccdb health endpoint repeatedly fails.
set -u

HEALTH_URL="${CCDB_HEALTH_URL:-http://127.0.0.1:9876/api/health}"
SERVICE="${CCDB_SERVICE:-atlas.service}"
RETRIES="${CCDB_HEALTH_RETRIES:-3}"
RETRY_DELAY="${CCDB_HEALTH_RETRY_DELAY:-5}"

# Optional Alerts channel pings (off by default; CCDB_HEALTH_ALERTS=on turns them on).
# The bot may be down, so this posts straight to Discord with the bot's own token.
# Settings come from the environment or, when unset there, from the bot's .env file.
ENV_FILE="${CCDB_ENV_FILE:-$(dirname "$0")/../.env}"
env_value() {
    # Read one KEY=value line without sourcing the file; strip surrounding quotes.
    [ -r "$ENV_FILE" ] || return 0
    sed -n "s/^[[:space:]]*$1=//p" "$ENV_FILE" | tail -n 1 | sed -e "s/^[\"']//" -e "s/[\"']$//"
}
ALERTS="${CCDB_HEALTH_ALERTS:-$(env_value CCDB_HEALTH_ALERTS)}"
ALERTS_ON=0
case "${ALERTS,,}" in 1 | on | true | yes) ALERTS_ON=1 ;; esac
ALERT_AFTER="${CCDB_HEALTH_ALERT_AFTER:-2}"
[[ "$ALERT_AFTER" =~ ^[1-9][0-9]*$ ]] || ALERT_AFTER=2
STATE_DIR="${CCDB_HEALTH_STATE_DIR:-${XDG_STATE_HOME:-$HOME/.local/state}/ccdb/health}"

if ! [[ "$RETRIES" =~ ^[1-9][0-9]*$ ]] || ! [[ "$RETRY_DELAY" =~ ^[0-9]+$ ]]; then
    echo "[health-check] Invalid retry configuration" >&2
    exit 2
fi

healthy=0
for ((attempt = 1; attempt <= RETRIES; attempt++)); do
    response=$(curl --fail --silent --show-error --max-time 10 "$HEALTH_URL" 2>/dev/null || true)
    if printf '%s' "$response" | grep -Eq '"status"[[:space:]]*:[[:space:]]*"ok"'; then
        healthy=1
        break
    fi
    if [ "$attempt" -lt "$RETRIES" ]; then
        sleep "$RETRY_DELAY"
    fi
done

send_alert() {
    # Post one message to the Alerts channel. The token goes in on stdin, never argv.
    local channel token body
    channel="${CCDB_ALERTS_CHANNEL_ID:-$(env_value CCDB_ALERTS_CHANNEL_ID)}"
    token="${DISCORD_BOT_TOKEN:-$(env_value DISCORD_BOT_TOKEN)}"
    if ! [[ "$channel" =~ ^[0-9]+$ ]] || [ -z "$token" ]; then
        echo "[health-check] Alerts on but no alerts channel or bot token; ping skipped" >&2
        return 1
    fi
    body=$(printf '{"content":"%s","allowed_mentions":{"parse":[]}}' "$1")
    if printf 'header = "Authorization: Bot %s"\n' "$token" | curl --config - --fail \
        --silent --show-error --max-time 15 -X POST -H "Content-Type: application/json" \
        --data-binary "$body" "https://discord.com/api/v10/channels/$channel/messages" \
        >/dev/null; then
        return 0
    fi
    echo "[health-check] Alerts ping failed; will try again next check" >&2
    return 1
}

if [ "$healthy" -eq 1 ]; then
    if [ "$ALERTS_ON" -eq 1 ] && [ -d "$STATE_DIR" ]; then
        if [ -e "$STATE_DIR/alerted" ]; then
            since=$(cat "$STATE_DIR/down_since" 2>/dev/null || echo "")
            minutes=""
            [[ "$since" =~ ^[0-9]+$ ]] && minutes=$((($(date +%s) - since + 59) / 60))
            [ -n "$minutes" ] && [ "$minutes" -lt 1 ] && minutes=1
            msg='**🟢 The Discord Bot is back**\nIt answers again.'
            [ -n "$minutes" ] && msg="$msg\\nIt was down for about $minutes min."
            send_alert "$msg" || exit 0  # keep the state so the back ping is retried
        fi
        rm -f "$STATE_DIR/alerted" "$STATE_DIR/fails" "$STATE_DIR/down_since"
    fi
    exit 0
fi

echo "[health-check] Health failed $RETRIES time(s); restarting $SERVICE" >&2
systemctl --user restart "$SERVICE"
restart_status=$?
[ "$restart_status" -ne 0 ] && echo "[health-check] Restart of $SERVICE failed" >&2

if [ "$ALERTS_ON" -eq 1 ] && mkdir -p "$STATE_DIR"; then
    fails=$(cat "$STATE_DIR/fails" 2>/dev/null || echo 0)
    [[ "$fails" =~ ^[0-9]+$ ]] || fails=0
    fails=$((fails + 1))
    echo "$fails" >"$STATE_DIR/fails"
    [ -e "$STATE_DIR/down_since" ] || date +%s >"$STATE_DIR/down_since"
    if [ ! -e "$STATE_DIR/alerted" ] && { [ "$fails" -ge "$ALERT_AFTER" ] || [ "$restart_status" -ne 0 ]; }; then
        if [ "$restart_status" -ne 0 ]; then
            msg='**🔴 The Discord Bot is down**\nI tried to restart it, but that failed.\nI will keep trying and ping once more when it is back.'
        else
            msg="**🔴 The Discord Bot is down**\\nIt missed $fails checks in a row.\\nI restarted it and will ping once more when it is back."
        fi
        send_alert "$msg" && touch "$STATE_DIR/alerted"
    fi
fi
exit "$restart_status"
