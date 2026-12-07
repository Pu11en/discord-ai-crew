#!/usr/bin/env bash
# Run the Deck as its own always-on user service (systemd --user, Restart=on-failure).
#
#   deck-service.sh print-unit --session DIR --port N [--name deck] [--grill-home DIR]
#   deck-service.sh install    --session DIR --port N [--name deck] [--grill-home DIR]
#   deck-service.sh install    --deck --port N [--name deck] [--grill-home DIR]   every project as a tab
#                              (print-unit takes --deck too)
#   deck-service.sh uninstall  [--name deck]
#   deck-service.sh status     [--name deck]
#   deck-service.sh rotate     [--name deck]                      new phone token, then restart
#
# install writes exactly what print-unit prints to ~/.config/systemd/user/<name>.service.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SERVER="$HERE/server.mjs"
UNIT_DIR="${XDG_CONFIG_HOME:-$HOME/.config}/systemd/user"

die() { echo "deck-service: $*" >&2; exit 2; }

cmd="${1:-}"; [ -n "$cmd" ] || die "usage: deck-service.sh print-unit|install|uninstall|status|rotate [--name N] [--session DIR] [--port N] [--grill-home DIR]"
shift
name="deck"; session=""; deck=""; port=""; grill_home="${GRILL_HOME:-$HOME/.grill-with-ui}"
while [ $# -gt 0 ]; do
  case "$1" in
    --name) name="${2:?--name needs a value}"; shift 2 ;;
    --session) session="${2:?--session needs a folder}"; shift 2 ;;
    --deck) deck=1; shift ;;
    --port) port="${2:?--port needs a number}"; shift 2 ;;
    --grill-home) grill_home="${2:?--grill-home needs a folder}"; shift 2 ;;
    *) die "unknown argument: $1" ;;
  esac
done
# The live Deck runs as grill-page on 8790; this script must never replace or collide with it.
[ "$name" != "grill-page" ] || die "refusing the name grill-page: that is the live Deck"
[[ "$name" =~ ^[A-Za-z0-9][A-Za-z0-9_.-]*$ ]] || die "--name may only use letters, digits, . _ -"
unit="$UNIT_DIR/$name.service"

need_serve_args() {
  if [ -n "$deck" ]; then
    [ -z "$session" ] || die "use --deck or --session DIR, not both"
  else
    [ -n "$session" ] || die "--session DIR (or --deck) is required"
    [ -d "$session" ] || die "no such session folder: $session"
  fi
  [ -n "$port" ] || die "--port N is required (a fixed port keeps the phone link the same)"
  [[ "$port" =~ ^[0-9]{1,5}$ ]] || die "--port must be a number from 1 to 65535"
  port=$((10#$port))  # 08790 is 8790 to the server, so compare the number
  [ "$port" -ge 1 ] && [ "$port" -le 65535 ] || die "--port must be a number from 1 to 65535"
  [ "$port" -ne 8790 ] || die "refusing port 8790: the live Deck uses it"
  [ -n "$deck" ] || session="$(cd "$session" && pwd)"
  mkdir -p "$grill_home"; grill_home="$(cd "$grill_home" && pwd)"
  # --deck: one server for every session in GRILL_HOME; its output and server file live there.
  if [ -n "$deck" ]; then out_dir="$grill_home"; serve_args="--deck"; log="$grill_home/deck-serve.log"; server_json="$grill_home/deck-server.json"; what="every project in $grill_home"
  else out_dir="$session"; serve_args="--session \"$session\""; log="$session/serve.log"; server_json="$session/server.json"; what="$session"; fi
  # systemd reads % as a specifier, $ as a variable, " and \ as quoting, and a newline ends the line.
  node="$(command -v node)" || die "node is not on PATH"
  for p in "$out_dir" "$grill_home" "$SERVER" "$node" "$HOME"; do
    [[ "$p" != *[%\"\$\\]* && "$p" != *$'\n'* ]] || die "path has a character a unit file cannot hold (% \" \$ \\ or a newline): $p"
  done
}

print_unit() {  # after need_serve_args, which sets node
  # stdout goes to a plain file, not the journal: under the journal's socket the server would
  # think an agent reads its output and the page would always say "listening".
  cat <<EOF
[Unit]
Description=Deck (grill-with-ui) for $what on port $port

[Service]
Type=simple
Environment="PATH=$(dirname "$node"):/usr/bin:/bin"
Environment="HOME=$HOME"
Environment="GRILL_HOME=$grill_home"
ExecStart="$node" "$SERVER" serve $serve_args --lan --port $port
Restart=on-failure
RestartSec=2
StandardOutput=append:$log
StandardError=inherit

[Install]
WantedBy=default.target
EOF
}

unit_session() { sed -n 's/^ExecStart=.* --session "\(.*\)" --lan .*/\1/p' "$unit" 2>/dev/null || true; }
unit_home() { sed -n 's/^Environment="GRILL_HOME=\(.*\)"$/\1/p' "$unit" 2>/dev/null || true; }
# The server file the unit's server writes: deck-server.json in GRILL_HOME for --deck, else server.json in the session.
unit_server_json() {
  if grep -q '^ExecStart=.* serve --deck ' "$unit" 2>/dev/null; then local h; h="$(unit_home)"; [ -n "$h" ] && echo "$h/deck-server.json"
  else local s; s="$(unit_session)"; [ -n "$s" ] && echo "$s/server.json"; fi
  return 0
}

link() {  # the phone link, once the server has written it
  local f; f="$(unit_server_json)"
  [ -n "$f" ] || return 0
  for _ in $(seq 1 50); do
    if [ -f "$f" ] && grep -q '"lanUrl"' "$f"; then
      sed -n 's/.*"lanUrl": *"\([^"]*\)".*/phone link: \1/p' "$f"; return 0
    fi
    sleep 0.2
  done
  echo "phone link: not ready yet; see: systemctl --user status $name" >&2
}

case "$cmd" in
  print-unit) need_serve_args; print_unit ;;
  install)
    need_serve_args
    mkdir -p "$UNIT_DIR"
    if [ -f "$server_json" ]; then
      pid="$(sed -n 's/.*"pid": *\([0-9][0-9]*\).*/\1/p' "$server_json")"
      kind="session"; [ -z "$deck" ] || kind="deck"
      if [ -n "$pid" ] && kill -0 "$pid" 2>/dev/null; then die "a server is already running for this $kind (pid $pid); stop it first"; fi
      rm -f "$server_json"  # stale: so link() reports this server, not the old one
    fi
    print_unit > "$unit"
    systemctl --user daemon-reload
    systemctl --user enable --now "$name.service"
    echo "installed $unit"
    link ;;
  uninstall)
    [ -f "$unit" ] || die "no unit $unit"
    systemctl --user disable --now "$name.service" || true
    rm -f "$unit"
    systemctl --user daemon-reload
    echo "removed $unit" ;;
  status)
    systemctl --user --no-pager status "$name.service" || true
    link ;;
  rotate)
    [ -f "$unit" ] || die "no unit $unit"
    echo "note: every Deck using $(sed -n 's/^Environment="GRILL_HOME=\(.*\)"$/\1/p' "$unit") shares this token; their links change at their next restart" >&2
    GRILL_HOME="$(sed -n 's/^Environment="GRILL_HOME=\(.*\)"$/\1/p' "$unit")" node "$SERVER" token --rotate
    sj="$(unit_server_json)"; [ -z "$sj" ] || rm -f "$sj"  # so link() waits for the new token
    systemctl --user restart "$name.service"
    link ;;
  *) die "unknown command: $cmd" ;;
esac
