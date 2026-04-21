#!/bin/bash
# ── drone_recon — Linux launcher ──────────────────────────────────────────────
# Runs the full mission inside Docker with GPU + X11 forwarding.
#
# Usage:
#   ./docker/run_linux.sh                          # full mission, default output
#   OUTPUT_DIR=~/recon_close ./docker/run_linux.sh # custom output dir
#   HEADLESS=true ./docker/run_linux.sh            # no Gazebo GUI window
# ─────────────────────────────────────────────────────────────────────────────
set -e
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# ── Allow Docker to connect to the host X11 server ────────────────────────────
xhost +local:docker > /dev/null 2>&1 || true

# ── Export env vars (docker-compose picks these up) ───────────────────────────
export DISPLAY="${DISPLAY:-:0}"
export OUTPUT_DIR="${OUTPUT_DIR:-$HOME/recon_output}"
export NETWORK_MODE="${NETWORK_MODE:-host}"

# ── Resolve .env for SAM3_WEIGHTS_PATH if not already set ─────────────────────
if [ -f "$SCRIPT_DIR/.env" ]; then
    set -a
    source "$SCRIPT_DIR/.env"
    set +a
fi

if [ -z "$SAM3_WEIGHTS_PATH" ] || [ ! -f "$SAM3_WEIGHTS_PATH" ]; then
    echo ""
    echo "ERROR: SAM3_WEIGHTS_PATH is not set or file not found."
    echo "Edit docker/.env and set SAM3_WEIGHTS_PATH to the absolute path of sam3.pt"
    echo ""
    exit 1
fi

mkdir -p "$OUTPUT_DIR"

echo "──────────────────────────────────────────────"
echo " drone_recon Docker launcher (Linux)"
echo "  DISPLAY        : $DISPLAY"
echo "  SAM3 weights   : $SAM3_WEIGHTS_PATH"
echo "  Output dir     : $OUTPUT_DIR"
echo "  Network mode   : $NETWORK_MODE"
echo "──────────────────────────────────────────────"
echo ""

docker compose \
    -f "$SCRIPT_DIR/docker-compose.yml" \
    --env-file "$SCRIPT_DIR/.env" \
    up --build
