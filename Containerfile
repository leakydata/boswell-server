FROM python:3.13-slim

COPY --from=ghcr.io/astral-sh/uv:0.11.32 /uv /uvx /bin/
WORKDIR /app

RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 libsndfile1 libasound2t64 \
    && rm -rf /var/lib/apt/lists/*

COPY pyproject.toml uv.lock README.md ./
COPY boswell_server ./boswell_server
RUN uv sync --locked --no-dev --no-editable

ENV PATH="/app/.venv/bin:$PATH" \
    HOME=/data \
    BOSWELL_SERVER_DATA=/data \
    BOSWELL_SERVER_MODELS=/data/models \
    HF_HOME=/data/models/hf

USER 10001:10001
EXPOSE 8765
ENTRYPOINT ["boswell-server"]
CMD ["serve", "--host", "0.0.0.0"]
