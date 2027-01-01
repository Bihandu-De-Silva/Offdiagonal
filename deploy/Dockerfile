# The public demo (docs/hosting.md). Build it from the root of the repository:
#   docker build -f deploy/Dockerfile -t offdiagonal-demo .

FROM node:26-slim@sha256:a74d637856659a6f5bb7e8e815a0c9c0be1901711ae0d0279c1e8a53e8d0c27e AS view
WORKDIR /build/view
COPY view/package.json view/package-lock.json ./
RUN npm ci --ignore-scripts
COPY view/ ./
RUN npm run build

FROM ghcr.io/astral-sh/uv:0.14.0@sha256:63f073253f2826c7776cfd6072c08003422c4ada0ed87c7edc734ad2358f2c7f AS uv

FROM python:3.15-slim@sha256:0f67aa500f18586fe4e9bb124c4431661e28e5254fddab76027fc8b8fc751b8a
COPY --from=uv /uv /usr/local/bin/uv
WORKDIR /app
COPY pyproject.toml uv.lock README.md LICENSE ./
RUN uv sync --locked --no-dev --no-install-project --no-cache --python /usr/local/bin/python3
COPY src/ src/
COPY --from=view /build/src/offdiagonal/static/map.html src/offdiagonal/static/map.html
RUN uv sync --locked --no-dev --no-editable --no-cache --python /usr/local/bin/python3

# The demo is prepared now, by the same user that serves it. The server itself starts no process.
RUN useradd --create-home --uid 1000 demo
USER demo
ENV OFFDIAGONAL_HOME=/home/demo/template PATH=/app/.venv/bin:$PATH PYTHONUNBUFFERED=1
RUN offdiagonal demo

EXPOSE 8000
# DEMO_HOSTNAME is the public name, without https://. Render sets its own variable for it.
CMD ["sh", "-c", "exec offdiagonal serve-demo --bind 0.0.0.0 --port \"${PORT:-8000}\" --hostname \"${DEMO_HOSTNAME:-${RENDER_EXTERNAL_HOSTNAME:-localhost}}\""]
