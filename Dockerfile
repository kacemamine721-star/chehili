# tn-wildfire: reproducible environment for the science pipeline (CLI, tests, notebooks).
# Data, outputs, configs and credentials are mounted at run time (see compose.yaml); the image holds code only.
FROM ghcr.io/astral-sh/uv:0.13.9 AS uv

FROM python:3.11.14-slim-trixie

COPY --from=uv /uv /uvx /usr/local/bin/

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PROJECT_ENVIRONMENT=/opt/venv \
    PATH=/opt/venv/bin:$PATH \
    PYTHONUNBUFFERED=1 \
    MPLBACKEND=Agg

# libexpat1: GDAL bundled in the rasterio / pyogrio wheels; libgomp1: OpenMP runtime for LightGBM (both absent from the slim image)
RUN apt-get update \
 && apt-get install -y --no-install-recommends libexpat1 libgomp1 \
 && rm -rf /var/lib/apt/lists/* \
 && useradd --create-home --uid 1000 app
WORKDIR /app

# 1) dependencies only (cached layer), exactly as pinned in uv.lock; the uv download cache stays out of the image
COPY pyproject.toml uv.lock README.md ./
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-install-project --extra science --extra spread --extra dev

# 2) the package itself
COPY src ./src
COPY tests ./tests
COPY configs ./configs
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --extra science --extra spread --extra dev \
 && mkdir -p /app/data /app/outputs /home/app/.config/earthengine \
 && chown -R app:app /app /home/app

USER app
ENTRYPOINT ["tn-wildfire"]
CMD ["--help"]
