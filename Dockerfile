# AeroLocate — multi-stage build. The runtime image carries no compilers and no npm: the web
# interface is server-rendered HTML with vanilla JS, which is one of the reasons it was built
# that way (DESIGN.md §5.2).
FROM python:3.12-slim AS build

ENV PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    UV_LINK_MODE=copy

RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential git \
    && rm -rf /var/lib/apt/lists/*

COPY --from=ghcr.io/astral-sh/uv:latest /uv /usr/local/bin/uv

WORKDIR /app
# dependency layer first, so a source change does not refetch the world
COPY pyproject.toml uv.lock README.md LICENSE ./
RUN uv sync --frozen --no-install-project --no-dev

COPY src ./src
RUN uv sync --frozen --no-dev


FROM python:3.12-slim AS runtime

# ffmpeg comes from the imageio-ffmpeg wheel, so it is not installed here; tesseract is for
# the optional OCR regional cue, and libGL/libglib are what opencv links against even in its
# headless build.
RUN apt-get update && apt-get install -y --no-install-recommends \
        tesseract-ocr libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/* \
    && useradd --create-home --uid 10001 aero

ENV PATH="/app/.venv/bin:$PATH" \
    PYTHONUNBUFFERED=1 \
    MPLBACKEND=Agg \
    AEROLOCATE_CACHE=/cache

COPY --from=build /app/.venv /app/.venv
COPY --from=build /app/src /app/src
COPY DESIGN.md DECISIONS.md THIRD_PARTY.md README.md LICENSE /app/
COPY cases /app/cases

RUN mkdir -p /cache /work && chown -R aero:aero /cache /work /app
USER aero
WORKDIR /work
VOLUME ["/cache", "/work"]

# The cache is a volume on purpose: an ADS-B day index costs ~4 GB of streaming to build and
# must survive the container.
EXPOSE 8077

HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD aerolocate --version > /dev/null || exit 1

ENTRYPOINT ["aerolocate"]
CMD ["doctor"]
