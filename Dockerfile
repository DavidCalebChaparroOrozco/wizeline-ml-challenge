FROM python:3.11-slim

# Install uv from the official image
COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /bin/

WORKDIR /app

# Optimizing bytecode and caching in a container
ENV UV_COMPILE_BYTECODE=1
ENV UV_LINK_MODE=copy

# Install dependencies first to take advantage of Docker layer caching
COPY pyproject.toml uv.lock README.md ./
RUN uv sync --frozen --no-install-project --no-dev

# Copy source code, data, and trained artifact
COPY src ./src
COPY data ./data
COPY models ./models
RUN mkdir -p outputs

# Install the project in non-editable mode
RUN uv sync --frozen --no-dev

EXPOSE 8000

# By default, it launches the REST API; the CLI can also be invoked via `docker run`
CMD ["uv", "run", "--no-sync", "uvicorn", "ml_challenge.api:app", "--host", "0.0.0.0", "--port", "8000"]
