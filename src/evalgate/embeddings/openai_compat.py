"""OpenAI-compatible `/embeddings` client (OpenAI, Gemini, Voyage, vLLM, etc.)."""

from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request

from evalgate.schemas import EmbeddingConfig

_RETRYABLE_STATUSES = {429, 500, 502, 503, 504}


class OpenAICompatEmbedder:
    """Calls any `/embeddings` endpoint using stdlib urllib with retries and backoff."""

    def __init__(self, config: EmbeddingConfig) -> None:
        self._config = config
        self._base_url = (config.base_url or "https://api.openai.com/v1").rstrip("/")
        api_key = os.environ.get(config.api_key_env, "").strip()
        if not api_key:
            raise OSError(
                f"Missing API key in environment variable '{config.api_key_env}' "
                f"for embedding provider '{config.kind}'."
            )
        self._api_key = api_key
        self.model_name = config.model

    def embed(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        payload = {"model": self._config.model, "input": texts}
        body = json.dumps(payload).encode("utf-8")
        url = f"{self._base_url}/embeddings"
        data = self._post_json(url, body)
        rows = data.get("data")
        if not isinstance(rows, list) or len(rows) != len(texts):
            raise RuntimeError(
                f"Unexpected embeddings response from {self._base_url}: "
                f"expected {len(texts)} vectors."
            )
        ordered = sorted(rows, key=lambda item: int(item.get("index", 0)))
        return [[float(x) for x in item["embedding"]] for item in ordered]

    def _post_json(self, url: str, body: bytes) -> dict:
        last_error: Exception | None = None
        for attempt in range(self._config.max_retries + 1):
            req = urllib.request.Request(
                url,
                data=body,
                headers={
                    "Content-Type": "application/json",
                    "Authorization": f"Bearer {self._api_key}",
                },
                method="POST",
            )
            try:
                with urllib.request.urlopen(req, timeout=self._config.timeout_seconds) as resp:
                    return json.loads(resp.read().decode("utf-8"))
            except urllib.error.HTTPError as exc:
                last_error = exc
                if exc.code not in _RETRYABLE_STATUSES or attempt >= self._config.max_retries:
                    raise RuntimeError(f"HTTP {exc.code} from {self._base_url}/embeddings") from exc
                time.sleep(0.5 * (2**attempt))
            except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
                last_error = exc
                if attempt >= self._config.max_retries:
                    break
                time.sleep(0.5 * (2**attempt))
        raise RuntimeError(f"Embedding request to {self._base_url} failed: {last_error}")
