FROM ghcr.io/astral-sh/uv:0.12.19-trixie-slim

RUN apt-get update && apt-get install -y \
    ca-certificates git \
    && rm -rf /var/lib/apt/lists/*

ENV UV_PYTHON_INSTALL_DIR=/opt/python \
    UV_PROJECT_ENVIRONMENT=/opt/venv \
    UV_LINK_MODE=copy \
    PATH="/opt/venv/bin:$PATH"

WORKDIR /sazam
COPY pyproject.toml uv.lock .python-version ./
ARG UV_EXTRAS=""
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --locked --no-install-project ${UV_EXTRAS}


COPY . .

CMD ["uv", "run", "python", "manage.py", "runserver", "0.0.0.0:8000"]
