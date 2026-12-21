FROM python:3.13-slim

COPY --from=ghcr.io/astral-sh/uv:latest /uv /usr/local/bin/uv

WORKDIR /app
ENV UV_COMPILE_BYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HF_HOME=/app/.cache/huggingface \
    PATH="/app/.venv/bin:$PATH"

# Dependencies first, so a code change does not reinstall them.
#
# The locked torch is the CUDA build, which pulls several GB of nvidia-* packages that a CPU-only
# API never uses. Everything happens in ONE RUN, so those files never end up in an image layer:
# install the lock, swap torch for the CPU wheel, then remove the CUDA packages.
COPY pyproject.toml uv.lock ./
RUN uv sync --locked --no-dev --no-install-project \
    && uv pip install --reinstall --no-deps torch --index-url https://download.pytorch.org/whl/cpu \
    && uv pip uninstall $(uv pip freeze | grep -i -E '^(nvidia|triton)' | cut -d= -f1) \
    && uv cache clean

# Only the cache folder needs to be writable. Copying with --chown avoids a recursive chown,
# which would copy the whole virtual environment into a second layer.
RUN useradd --create-home app && mkdir -p /app/.cache && chown app:app /app/.cache
COPY --chown=app:app backend ./backend
COPY --chown=app:app data/docs ./data/docs
USER app

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s \
    CMD python -c "import urllib.request as u; u.urlopen('http://localhost:8000/health')"

# Not "uv run": it would sync the lock again at start and bring the CUDA packages back.
CMD ["uvicorn", "backend.app.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
