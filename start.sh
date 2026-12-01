#!/usr/bin/env bash
# Start the CES 2027 OpenArm setup with one command: CAN up, UI built if needed, then Studio.
#
#   ./start.sh              CAN up, rebuild the UI if its sources changed, Studio (backend + UI) on :3000
#   ./start.sh --dev        same, but the UI from the dev server on :3000 (hot reload) and the backend on :7860
#   ./start.sh --tmux       run it inside tmux session "studio" (attach later with: tmux attach -t studio)
#   ./start.sh --no-can     skip the CAN setup (no arms connected, or a simulation only)
#   ./start.sh --build-ui   rebuild the UI even if it looks up to date
#   ./start.sh --dry-run    print what it would do, start nothing
#   ./start.sh --no-streamdeck  do not start the Stream Deck companion (started when a deck is plugged in)
#
# Environment: PORT (default 3000), CAN_IFACES (default "can0 can1 can2 can3"; only those present are set up).
# CAN: OpenArm's motors need CAN FD (1 Mbit/s, 5 Mbit/s data) and bus-off recovery (restart-ms 100); this asks for
# sudo once. A plugged-in Stream Deck gets the companion (recording, HiL and DAgger keys; see CES2027.md): in a
# second tmux window with --tmux, else in the background with its log in ~/.cache/physicalai-studio/streamdeck.log.
# Ctrl-C stops everything this script started.
set -euo pipefail

ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
BACKEND=$ROOT/application/backend
UI=$ROOT/application/ui
PORT=${PORT:-3000}
CAN_IFACES=${CAN_IFACES:-can0 can1 can2 can3}
export PATH=$HOME/.local/bin:$PATH

DEV=0 TMUX_RUN=0 CAN=1 BUILD_UI=0 DRY=0 DECK=auto DECK_PID=
for arg in "$@"; do
  case $arg in
    --dev) DEV=1 ;;
    --tmux) TMUX_RUN=1 ;;
    --no-can) CAN=0 ;;
    --build-ui) BUILD_UI=1 ;;
    --dry-run) DRY=1 ;;
    --streamdeck) DECK=1 ;;
    --no-streamdeck) DECK=0 ;;
    -h|--help) sed -n '2,16p' "$0"; exit 0 ;;
    *) echo "unknown option: $arg (see --help)"; exit 2 ;;
  esac
done

run() { if [ "$DRY" = 1 ]; then echo "would run: $*"; else "$@"; fi; }
say() { echo "[start] $*"; }

if [ "$TMUX_RUN" = 1 ] && [ -z "${TMUX:-}" ]; then
  command -v tmux >/dev/null || { say "tmux is not installed (sudo apt install tmux); run without --tmux"; exit 1; }
  args=()
  for arg in "$@"; do [ "$arg" != --tmux ] && args+=("$arg"); done
  exec tmux new-session -A -s studio "$0 ${args[*]:-}; echo; echo '[start] stopped; press Enter to close'; read -r"
fi

port_free() { ! ss -ltn "sport = :$1" 2>/dev/null | grep -q LISTEN; }

can_up() {
  local found=0 i info
  for i in $CAN_IFACES; do
    ip link show "$i" >/dev/null 2>&1 || continue
    found=1
    info=$(ip -details link show "$i")
    if grep -q LOWER_UP <<<"$info" && grep -q "dbitrate 5000000" <<<"$info" && grep -q "restart-ms 100" <<<"$info"; then
      say "$i already up (CAN FD 1M/5M, restart-ms 100)"
      continue
    fi
    say "$i: CAN FD 1M/5M, restart-ms 100"
    run sudo ip link set "$i" down
    run sudo ip link set "$i" type can bitrate 1000000 dbitrate 5000000 fd on restart-ms 100
    run sudo ip link set "$i" up
  done
  [ "$found" = 1 ] || say "no CAN interface among: $CAN_IFACES (USB-CAN adapter plugged in?); continuing without CAN"
}

ui_build() {
  cd "$UI"
  if [ ! -d node_modules ] || [ package-lock.json -nt node_modules ]; then run npm ci; fi
  if [ "$BUILD_UI" = 1 ] || [ ! -f dist/index.html ] || [ -n "$(find src package.json -newer dist/index.html -print -quit)" ]; then
    say "building the UI"
    run npm run build
  else
    say "UI build is up to date"
  fi
}

deck_start() {  # $1: the backend's port
  local cmd
  [ "$DECK" = 0 ] && return 0
  if ! grep -qsx 0fd9 /sys/bus/usb/devices/*/idVendor; then
    [ "$DECK" = 1 ] && say "--streamdeck: no Stream Deck (USB vendor 0fd9) is plugged in"
    return 0
  fi
  if ! "$BACKEND/.venv/bin/python" -c "from StreamDeck.DeviceManager import DeviceManager; DeviceManager()" 2>/dev/null; then
    say "a Stream Deck is plugged in, but the streamdeck package or libhidapi-libusb0 is missing (see CES2027.md); skipped"
    return 0
  fi
  cmd="cd '$BACKEND' && .venv/bin/python -m streamdeck_companion --url http://127.0.0.1:$1"
  if [ "$DRY" = 1 ]; then echo "would run: (stream deck) $cmd"; return 0; fi
  if [ -n "${TMUX:-}" ]; then
    tmux kill-window -t deck 2>/dev/null || true
    tmux new-window -d -n deck "$cmd; echo; echo '[start] Stream Deck companion stopped; press Enter to close'; read -r"
    say "Stream Deck companion in tmux window 'deck'"
  else
    mkdir -p "$HOME/.cache/physicalai-studio"
    bash -c "$cmd" >"$HOME/.cache/physicalai-studio/streamdeck.log" 2>&1 &
    DECK_PID=$!
    say "Stream Deck companion (pid $DECK_PID, log ~/.cache/physicalai-studio/streamdeck.log)"
  fi
}

[ "$CAN" = 1 ] && can_up

if [ "$DEV" = 0 ]; then
  port_free "$PORT" || { say "port $PORT is in use (another Studio?); stop it or set PORT"; exit 1; }
  ui_build
  say "Studio on http://localhost:$PORT (Ctrl-C stops it)"
  cd "$BACKEND"
  deck_start "$PORT"
  if [ "$DRY" = 1 ]; then echo "would run: STATIC_FILES_DIR=../ui/dist PORT=$PORT uv run --no-sync physicalai-studio serve"; exit 0; fi
  if [ -z "$DECK_PID" ]; then
    STATIC_FILES_DIR=../ui/dist PORT=$PORT exec uv run --no-sync physicalai-studio serve
  fi
  trap 'kill "$DECK_PID" 2>/dev/null' EXIT
  STATIC_FILES_DIR=../ui/dist PORT=$PORT uv run --no-sync physicalai-studio serve
fi

# --dev: backend on 7860 (the dev server's proxy target), UI dev server on PORT
for p in 7860 "$PORT"; do port_free "$p" || { say "port $p is in use (another Studio?)"; exit 1; }; done
cd "$UI"
if [ ! -d node_modules ] || [ package-lock.json -nt node_modules ]; then run npm ci; fi
deck_start 7860
if [ "$DRY" = 1 ]; then
  echo "would run: (backend) PORT=7860 uv run --no-sync physicalai-studio serve"
  echo "would run: (ui) npm start -- --port $PORT"
  exit 0
fi
(cd "$BACKEND" && PORT=7860 exec uv run --no-sync physicalai-studio serve) &
BACKEND_PID=$!
trap 'kill "$BACKEND_PID" ${DECK_PID:+"$DECK_PID"} 2>/dev/null; wait "$BACKEND_PID" 2>/dev/null' EXIT INT TERM
say "backend on :7860 (pid $BACKEND_PID), UI dev server on http://localhost:$PORT (Ctrl-C stops both)"
npm start -- --port "$PORT"
