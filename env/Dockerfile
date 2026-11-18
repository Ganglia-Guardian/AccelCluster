# AccelCluster Linux environment: dependencies from uv.lock, same code path on every host (docs/ENVIRONMENT.md).
# Build from the repo root:  docker build -f env/Dockerfile -t accelcluster:dev .
# Run with env/acrun.sh, which mounts the work folder, this repo and the read-only NAS; the image holds no data.
FROM python:3.12-slim-bookworm
COPY --from=ghcr.io/astral-sh/uv:0.11.29 /uv /uvx /usr/local/bin/
ENV UV_PROJECT_ENVIRONMENT=/opt/venv \
    UV_LINK_MODE=copy \
    UV_COMPILE_BYTECODE=1 \
    UV_PYTHON_DOWNLOADS=never
WORKDIR /src
# dependencies first (cached layer), then the project itself (editable, so a mounted /src is live code)
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --extra hmm --extra stats --no-install-project
COPY . .
RUN uv sync --frozen --extra hmm --extra stats
ENV PATH=/opt/venv/bin:$PATH \
    VIRTUAL_ENV=/opt/venv
WORKDIR /work
