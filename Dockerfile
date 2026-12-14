# syntax=docker/dockerfile:1
# (the line above selects the modern Dockerfile syntax: cache mounts, heredocs...)
# Serving image of the churn API: multi-stage build, no training tools, non-root user.
#
#   docker build -t churn-api .                                   # model from models/
#   docker build --build-arg MODEL_DIR=models/champion -t churn-api .

# ---- Stage 1: build the virtual environment ---------------------------------------
# A slim Debian image with Python 3.12: small, and the same Python as the project.
FROM python:3.12-slim AS builder
# Copy the uv binary from its official image (pinned version: reproducible builds).
COPY --from=ghcr.io/astral-sh/uv:0.10.11 /uv /bin/uv
# COMPILE_BYTECODE: .pyc files built now, so the container starts faster;
# LINK_MODE=copy: real files in the venv (no links to a cache that the next stage lacks);
# PYTHON_DOWNLOADS=never: use the Python of the image, never download another one.
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy UV_PYTHON_DOWNLOADS=never
# Every following command runs in /app (created if needed).
WORKDIR /app

# Dependencies first: this layer stays cached as long as the lock file does not change.
COPY pyproject.toml uv.lock ./
# --frozen: exactly uv.lock; --no-dev: no pytest or ruff; --no-install-project: only the
# third-party packages for now (our code is not copied yet).
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-dev --no-install-project

# Then the code (changes often, so it comes last).
COPY README.md ./
COPY src ./src
# Install our package itself; --no-editable copies it into the venv, so the runtime
# stage needs the venv only, not the source folder.
RUN uv sync --frozen --no-dev --no-editable

# ---- Stage 2: the runtime image --------------------------------------------------
# A fresh image: uv, caches and build files of stage 1 are left behind.
FROM python:3.12-slim AS runtime
# Which model to bake in, chosen at build time: --build-arg MODEL_DIR=models/champion
ARG MODEL_DIR=models
# An unprivileged user: a compromised process is not root in the container.
RUN useradd --uid 1000 --create-home app
WORKDIR /app
# Only the virtual environment comes from stage 1 (Python packages + our package).
COPY --from=builder /app/.venv /app/.venv
# The model and its metadata (version): the image is a complete, immutable release.
COPY ${MODEL_DIR}/model.joblib ${MODEL_DIR}/metadata.json /app/model/

# PATH: the venv first, so "uvicorn" is the venv's; PYTHONUNBUFFERED: logs appear at once
# (not held in a buffer); MODEL_PATH: where the API finds the model.
ENV PATH="/app/.venv/bin:$PATH" \
    PYTHONUNBUFFERED=1 \
    MODEL_PATH=/app/model/model.joblib
# From here on, everything runs as the user app (uid 1000), not root. The numeric id lets
# Kubernetes check runAsNonRoot without reading /etc/passwd of the image.
USER 1000
# Documentation of the port the app listens on (publishing it is "docker run -p").
EXPOSE 8000
# Docker calls /health every 30 s: the status becomes (healthy) or (unhealthy).
HEALTHCHECK --interval=30s --timeout=3s --start-period=10s \
    CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')"]
# One process per container: scale with more containers (replicas), not more workers.
# --host 0.0.0.0: listen on every interface, or the port is unreachable from outside.
CMD ["uvicorn", "churn.api:app", "--host", "0.0.0.0", "--port", "8000"]
