#!/bin/bash
# ── drone_recon container entrypoint ─────────────────────────────────────────
set -e

# ── Validate SAM3 weights ─────────────────────────────────────────────────────
SAM3_PT=/root/ros2_ws/build/drone_recon/sam3/sam3.pt
if [ ! -f "$SAM3_PT" ]; then
    echo ""
    echo "ERROR: SAM3 weights not found at $SAM3_PT"
    echo ""
    echo "Mount the weights file before starting the container:"
    echo "  Linux/WSL2 : set SAM3_WEIGHTS_PATH in docker/.env"
    echo "  Example    : SAM3_WEIGHTS_PATH=/path/to/sam3.pt"
    echo ""
    exit 1
fi

# ── Virtual display (headless mode when no DISPLAY is forwarded) ───────────────
# Gazebo's ogre2 renderer needs a display even in headless mode to produce
# camera images. Xvfb provides a virtual framebuffer without a physical screen.
if [ -z "$DISPLAY" ]; then
    echo "[entrypoint] No DISPLAY set — starting Xvfb virtual display on :99"
    Xvfb :99 -screen 0 1280x720x24 -ac +extension GLX +render -noreset &
    export DISPLAY=:99
    sleep 1
else
    echo "[entrypoint] Using DISPLAY=$DISPLAY"
fi

# ── Source ROS 2 + workspace ──────────────────────────────────────────────────
source /opt/ros/jazzy/setup.bash
source /root/ros2_ws/install/setup.bash

echo "[entrypoint] ROS_DISTRO=$ROS_DISTRO  |  workspace: /root/ros2_ws"
echo "[entrypoint] SAM3 weights: $SAM3_PT"
echo ""

exec "$@"
