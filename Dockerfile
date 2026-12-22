FROM python:3.12-slim AS builder

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /build
COPY pyproject.toml LICENSE README.md ./
COPY src ./src

RUN pip install --no-cache-dir --prefix=/install ".[api]"

FROM python:3.12-slim AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

RUN useradd --create-home --shell /usr/sbin/nologin evalgate
WORKDIR /app

COPY --from=builder /install /usr/local
COPY configs ./configs
COPY datasets ./datasets
COPY history ./history

RUN chown -R evalgate:evalgate /app
USER evalgate

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=5s --retries=3 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=3)"

CMD ["evalgate", "serve", "--host", "0.0.0.0", "--port", "8000", "--history-dir", "history", "--configs-dir", "configs"]
