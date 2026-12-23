# syntax=docker/dockerfile:1.7
# Armor Vision v2: Clean PyTorch + Lightning + Hydra + OpenVINO 2025.2 training & evaluation image.
# Completely independent of Ultralytics.

ARG BASE_IMAGE=pytorch/pytorch:2.6.0-cuda12.4-cudnn9-runtime
FROM ${BASE_IMAGE}

ARG DEBIAN_FRONTEND=noninteractive
ARG TZ=Asia/Shanghai
ARG USERNAME=dev
ARG USER_UID=1000
ARG USER_GID=1000

ENV TZ=${TZ} \
    LANG=C.UTF-8 \
    LC_ALL=C.UTF-8 \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/cache/huggingface \
    TORCH_HOME=/cache/torch \
    MPLCONFIGDIR=/tmp/matplotlib

# System utilities, Zsh shell/plugins, and minimal runtime libs for OpenCV / OpenVINO
RUN apt-get update && apt-get install -y --no-install-recommends \
    git \
    curl \
    ca-certificates \
    tzdata \
    libgl1 \
    libglib2.0-0 \
    libgomp1 \
    sudo \
    tmux \
    vim \
    ripgrep \
    zsh \
    zsh-autosuggestions \
    zsh-syntax-highlighting \
    fzf \
    && ln -snf /usr/share/zoneinfo/${TZ} /etc/localtime \
    && echo ${TZ} > /etc/timezone \
    && apt-get clean \
    && rm -rf /var/lib/apt/lists/*

# Create non-root developer user matching host UID/GID so mounted files keep host ownership
RUN existing_user=$(getent passwd "${USER_UID}" | cut -d: -f1 || true) \
    && if [ -n "${existing_user}" ] && [ "${existing_user}" != "${USERNAME}" ]; then \
        usermod -l "${USERNAME}" -d "/home/${USERNAME}" -m -s /usr/bin/zsh "${existing_user}" \
        && groupmod -n "${USERNAME}" "$(id -gn "${USERNAME}")" || true; \
    else \
        groupadd --gid "${USER_GID}" "${USERNAME}" || true; \
        useradd --uid "${USER_UID}" --gid "${USER_GID}" -m -s /usr/bin/zsh "${USERNAME}" || true; \
    fi \
    && echo "${USERNAME} ALL=(ALL) NOPASSWD:ALL" > /etc/sudoers.d/${USERNAME} \
    && chmod 0440 /etc/sudoers.d/${USERNAME} \
    && mkdir -p /workspace /cache/huggingface /cache/torch /data \
    && chown -R "${USER_UID}:${USER_GID}" /workspace /cache /home/${USERNAME}

# Install Oh My Zsh (git plugin + theme) and project Zsh config (autosuggestions + syntax-highlighting)
RUN git clone --depth=1 https://github.com/ohmyzsh/ohmyzsh.git "/home/${USERNAME}/.oh-my-zsh" \
    && chown -R "${USER_UID}:${USER_GID}" "/home/${USERNAME}/.oh-my-zsh"
COPY --chown=${USER_UID}:${USER_GID} docker/zshrc /home/${USERNAME}/.zshrc

# Initialize Conda shell integration for bash / login shells (Zsh sources conda.sh in docker/zshrc)
RUN if [ -f /opt/conda/etc/profile.d/conda.sh ]; then \
        ln -sf /opt/conda/etc/profile.d/conda.sh /etc/profile.d/conda.sh; \
    fi \
    && printf '\n# Initialize Conda shell integration\n[ -f /opt/conda/etc/profile.d/conda.sh ] && source /opt/conda/etc/profile.d/conda.sh\n' >> "/home/${USERNAME}/.bashrc" \
    && chown "${USER_UID}:${USER_GID}" "/home/${USERNAME}/.bashrc"

WORKDIR /workspace

# Install pinned Python dependencies first for maximal Docker layer cache reuse.
# Torch & torchvision come from the official PyTorch CUDA base image.
COPY docker/requirements.lock.txt /tmp/requirements.lock.txt
RUN pip install --no-cache-dir -r /tmp/requirements.lock.txt \
    && rm -f /tmp/requirements.lock.txt

# Copy project metadata & source to register editable package entrypoints
COPY --chown=${USER_UID}:${USER_GID} pyproject.toml /workspace/pyproject.toml
COPY --chown=${USER_UID}:${USER_GID} src /workspace/src
RUN pip install --no-cache-dir --no-deps --no-build-isolation -e /workspace

USER ${USERNAME}

CMD ["zsh"]
