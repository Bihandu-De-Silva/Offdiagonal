# The public demo (docs/hosting.md). Build it from the root of the repository:
#   docker build -f deploy/Dockerfile -t offdiagonal-demo .

FROM node:24-slim@sha256:57701ab7c5e907b8a28c043c4ae5dad66156fc2016bc05602f07d688cf2c0202 AS view
WORKDIR /build/view
COPY view/package.json view/package-lock.json ./
RUN npm ci --ignore-scripts
COPY view/ ./
RUN npm run build

FROM ghcr.io/astral-sh/uv:0.14.0@sha256:63f073253f2826c7776cfd6072c08003422c4ada0ed87c7edc734ad2358f2c7f AS uv

FROM python:3.13-slim@sha256:8ecf205d1da0963036b80808e1d91b2a92c6eb305ecf9e663b5b4934e33d0f1f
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
