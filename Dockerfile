FROM python:3.12-slim-bookworm
COPY --from=ghcr.io/astral-sh/uv:0.11.19 /uv /bin/uv
WORKDIR /app
ENV PATH="/app/.venv/bin:$PATH" PYTHONPATH=/app PYTHONDONTWRITEBYTECODE=1 UV_NO_CACHE=1
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# Keep the locked versions but use the CPU build of Torch instead of pulling CUDA.
COPY pyproject.toml uv.lock ./
RUN uv sync --locked --no-install-project --extra onnx --extra fixtures \
    && uv export --locked --all-extras --no-emit-project --no-hashes -o /tmp/pins.txt \
    && uv pip install --torch-backend cpu -c /tmp/pins.txt torch
COPY load_tests/prepare_tensor_fixture.py load_tests/
RUN python -m load_tests.prepare_tensor_fixture

COPY . .
ENV HOME=/tmp
USER 10001
CMD ["sh", "-ec", "alembic upgrade head && exec uvicorn api.main:create_app --factory --host 0.0.0.0 --no-access-log"]
