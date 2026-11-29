# Multi-stage Docker build: Stage 1 builds Rust PyO3 wheel (`tracecraft_core`),
# Stage 2 ships lean python:3.12-slim runtime with zero Rust compiler bloat.
FROM rust:1.83-slim-bookworm AS rust-builder

RUN apt-get update && apt-get install -y --no-install-recommends \
    python3 python3-pip python3-venv \
    && rm -rf /var/lib/apt/lists/*
RUN pip3 install --no-cache-dir --break-system-packages "maturin>=1.7,<2.0"

WORKDIR /build
COPY native/tracecraft_core /build/native/tracecraft_core
RUN maturin build --release -m /build/native/tracecraft_core/Cargo.toml --out /wheels

FROM python:3.12-slim-bookworm

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    libglib2.0-0 libgl1 \
    && rm -rf /var/lib/apt/lists/*

COPY engine/requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY --from=rust-builder /wheels/*.whl /tmp/
RUN pip install --no-cache-dir /tmp/*.whl && rm -f /tmp/*.whl

COPY engine ./engine

RUN useradd -m -u 10001 appuser && chown -R appuser:appuser /app
USER appuser

EXPOSE 8000

CMD ["uvicorn", "engine.api:app", "--host", "0.0.0.0", "--port", "8000"]
