# ──────────────────────────────────────────────────────────────────────────────
# drone_recon — Docker image
#
# Stack: Ubuntu 24.04 + CUDA 12.4 + ROS 2 Jazzy + Gazebo Harmonic + SAM3
#
# Build (from repo root):
#   docker build -f docker/Dockerfile -t drone_recon:latest .
#
# Or via compose:
#   docker compose -f docker/docker-compose.yml build
# ──────────────────────────────────────────────────────────────────────────────

FROM nvcr.io/nvidia/cuda:12.4.1-cudnn-runtime-ubuntu24.04

# ── Build-time defaults ────────────────────────────────────────────────────────
ARG DEBIAN_FRONTEND=noninteractive
ENV LANG=en_US.UTF-8
ENV LC_ALL=en_US.UTF-8
ENV ROS_DISTRO=jazzy

# ── Locale + base utilities ────────────────────────────────────────────────────
RUN apt-get update && apt-get install -y --no-install-recommends \
        locales curl gnupg2 lsb-release ca-certificates \
        xvfb \
    && locale-gen en_US.UTF-8 \
    && rm -rf /var/lib/apt/lists/*

# ── ROS 2 Jazzy apt repository ─────────────────────────────────────────────────
RUN curl -sSL https://raw.githubusercontent.com/ros/rosdistro/master/ros.key \
        -o /usr/share/keyrings/ros-archive-keyring.gpg && \
    echo "deb [arch=$(dpkg --print-architecture) \
      signed-by=/usr/share/keyrings/ros-archive-keyring.gpg] \
      http://packages.ros.org/ros2/ubuntu $(lsb_release -cs) main" \
      > /etc/apt/sources.list.d/ros2.list

# ── Gazebo Harmonic apt repository ────────────────────────────────────────────
RUN curl -sSL https://packages.osrfoundation.org/gazebo.gpg \
        -o /usr/share/keyrings/pkgs-osrf-archive-keyring.gpg && \
    echo "deb [arch=$(dpkg --print-architecture) \
      signed-by=/usr/share/keyrings/pkgs-osrf-archive-keyring.gpg] \
      http://packages.osrfoundation.org/gazebo/ubuntu-stable $(lsb_release -cs) main" \
      > /etc/apt/sources.list.d/gazebo-stable.list

# ── Install ROS 2 + Gazebo + bridge ───────────────────────────────────────────
RUN apt-get update && apt-get install -y --no-install-recommends \
        # ROS 2 base + Python tooling
        ros-jazzy-ros-base \
        ros-jazzy-cv-bridge \
        ros-jazzy-image-transport \
        python3-colcon-common-extensions \
        python3-rosdep \
        python3-pip \
        python3-numpy \
        python3-opencv \
        # ros_gz bridge + sim integration (pulls gz-harmonic as dep)
        ros-jazzy-ros-gz \
        # Gazebo Harmonic simulator (explicit to guarantee gz binary)
        gz-harmonic \
    && rm -rf /var/lib/apt/lists/*

# ── Python ML dependencies ─────────────────────────────────────────────────────
# numpy pinned to 1.26.x — must stay ABI-compatible with ros-jazzy-cv-bridge.
# torch uses CUDA 12.4 wheels. ultralytics is installed last so it does not
# silently upgrade numpy past 1.x.
RUN pip3 install --break-system-packages "numpy==1.26.*"

RUN pip3 install --break-system-packages \
        torch torchvision \
        --index-url https://download.pytorch.org/whl/cu124

RUN pip3 install --break-system-packages \
        "ultralytics>=8.3"

# ── Copy workspace source and build ───────────────────────────────────────────
# Workspace root is /root/ros2_ws so that os.path.expanduser('~/ros2_ws/...')
# resolves correctly inside the container.
WORKDIR /root/ros2_ws
COPY src/ src/

RUN . /opt/ros/jazzy/setup.sh && \
    colcon build \
        --symlink-install \
        --packages-select drone_recon \
        --cmake-args -DCMAKE_BUILD_TYPE=Release

# Create SAM3 weights directory so the volume mount target exists
RUN mkdir -p /root/ros2_ws/build/drone_recon/sam3

# ── Entrypoint ─────────────────────────────────────────────────────────────────
COPY docker/entrypoint.sh /entrypoint.sh
RUN chmod +x /entrypoint.sh

ENTRYPOINT ["/entrypoint.sh"]
CMD ["bash"]
