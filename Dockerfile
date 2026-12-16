# File: Dockerfile
# Multi-stage ROS 2 Humble container for cheap_arm_act (vla_arm_nodes)
# Stages: base -> dev (local dev & CI) | builder -> runtime (slim edge deploy)

# ==============================================================================
# Stage 1: base — Minimal ROS 2 Humble runtime, media libs & non-root user
# ==============================================================================
FROM ros:humble-ros-base AS base

ARG DEBIAN_FRONTEND=noninteractive
ARG USERNAME=devuser
ARG USER_UID=1000
ARG USER_GID=1000

ENV ROS_DISTRO=humble \
    ROS_DOMAIN_ID=42 \
    ROS_LOCALHOST_ONLY=1 \
    RMW_IMPLEMENTATION=rmw_fastrtps_cpp \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

RUN apt-get update && apt-get install -y --no-install-recommends \
    ca-certificates \
    curl \
    ffmpeg \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    libxrender1 \
    python3-pip \
    ros-humble-rmw-fastrtps-cpp \
    ros-humble-std-msgs \
    udev \
    usbutils \
    v4l-utils \
    && rm -rf /var/lib/apt/lists/*

# Map non-root user to host UID/GID and attach hardware peripheral groups
RUN set -eux; \
    for grp in dialout video plugdev; do \
        getent group "${grp}" >/dev/null || groupadd "${grp}"; \
    done; \
    if ! getent group "${USER_GID}" >/dev/null; then \
        groupadd --gid "${USER_GID}" "${USERNAME}"; \
    fi; \
    EXISTING_USER="$(getent passwd "${USER_UID}" | cut -d: -f1 || true)"; \
    if [ -n "${EXISTING_USER}" ] && [ "${EXISTING_USER}" != "${USERNAME}" ]; then \
        usermod --login "${USERNAME}" --move-home --home "/home/${USERNAME}" "${EXISTING_USER}"; \
    elif ! id -u "${USERNAME}" >/dev/null 2>&1; then \
        useradd --uid "${USER_UID}" --gid "${USER_GID}" --create-home --shell /bin/bash "${USERNAME}"; \
    fi; \
    usermod -aG dialout,video,plugdev "${USERNAME}"; \
    mkdir -p /workspace; \
    chown -R "${USER_UID}:${USER_GID}" /workspace "/home/${USERNAME}"

# Unified ROS 2 entrypoint (omits `set -u` because ROS setup.bash uses unset vars)
RUN printf '%s\n' \
    '#!/usr/bin/env bash' \
    'set -eo pipefail' \
    'source "/opt/ros/${ROS_DISTRO}/setup.bash"' \
    'if [ -f "/workspace/install/setup.bash" ]; then' \
    '    source "/workspace/install/setup.bash"' \
    'fi' \
    'exec "$@"' \
    > /usr/local/bin/ros_entrypoint.sh \
    && chmod +x /usr/local/bin/ros_entrypoint.sh \
    && printf '%s\n' \
    'source "/opt/ros/${ROS_DISTRO}/setup.bash"' \
    '[ -f "/workspace/install/setup.bash" ] && source "/workspace/install/setup.bash"' \
    >> /etc/bash.bashrc

WORKDIR /workspace
ENTRYPOINT ["/usr/local/bin/ros_entrypoint.sh"]
CMD ["bash"]

# ==============================================================================
# Stage 2: dev — Full development, colcon build, lint, typecheck & 4-tier pytest
# ==============================================================================
FROM base AS dev

ARG USERNAME=devuser

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    git \
    python3-colcon-common-extensions \
    python3-rosdep \
    && rm -rf /var/lib/apt/lists/*

# Install pinned Python dependencies BEFORE any source copy for optimal layer caching
COPY requirements.txt /tmp/requirements.txt
RUN python3 -m pip install --no-cache-dir -r /tmp/requirements.txt \
    && rm -f /tmp/requirements.txt

USER ${USERNAME}
WORKDIR /workspace
CMD ["sleep", "infinity"]

# ==============================================================================
# Stage 3: builder — Compiles ROS 2 package cleanly for slim runtime image
# ==============================================================================
FROM dev AS builder

COPY --chown=${USERNAME}:${USERNAME} . /workspace

RUN bash -eo pipefail -c '\
    mkdir -p /workspace/install /workspace/src /workspace/scripts; \
    source "/opt/ros/${ROS_DISTRO}/setup.bash"; \
    if [ -f "/workspace/src/vla_arm_nodes/package.xml" ]; then \
        colcon build --merge-install --packages-select vla_arm_nodes; \
    fi'

# ==============================================================================
# Stage 4: runtime — Slim deployment image (no compilers, pytest, ruff, or mypy)
# ==============================================================================
FROM base AS runtime

ARG USERNAME=devuser

COPY requirements.txt /tmp/requirements.txt
RUN grep -vE '^(pytest|hypothesis|ruff|mypy)==|^#|^$' /tmp/requirements.txt > /tmp/requirements-runtime.txt \
    && python3 -m pip install --no-cache-dir -r /tmp/requirements-runtime.txt \
    && rm -f /tmp/requirements.txt /tmp/requirements-runtime.txt

COPY --from=builder --chown=${USERNAME}:${USERNAME} /workspace/install /workspace/install
COPY --from=builder --chown=${USERNAME}:${USERNAME} /workspace/src /workspace/src
COPY --from=builder --chown=${USERNAME}:${USERNAME} /workspace/scripts /workspace/scripts

USER ${USERNAME}
WORKDIR /workspace
CMD ["ros2", "launch", "vla_arm_nodes", "deploy.launch.py"]
