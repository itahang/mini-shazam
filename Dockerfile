FROM ghcr.io/astral-sh/uv:0.12.19-trixie-slim

RUN apt-get update && apt-get install -y \
    ca-certificates git \
    && rm -rf /var/lib/apt/lists/*


WORKDIR /sazam
COPY pyproject.toml uv.lock ./
RUN uv sync --no-install-project 

COPY . .


CMD ["uv", "run", "python", "manage.py", "runserver", "0.0.0.0:8000"]