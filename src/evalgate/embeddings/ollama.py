"""Local Ollama `/api/embed` HTTP embedding client using stdlib urllib."""

from __future__ import annotations

import json
import time
import urllib.error
import urllib.request

from evalgate.schemas import EmbeddingConfig


class OllamaEmbedder:
    """Calls a local Ollama `/api/embed` endpoint with timeouts and exponential backoff."""

    def __init__(self, config: EmbeddingConfig) -> None:
        self._config = config
        self._base_url = (config.base_url or "http://localhost:11434").rstrip("/")
        self.model_name = config.model

    def embed(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        payload = {"model": self._config.model, "input": texts}
        body = json.dumps(payload).encode("utf-8")
        url = f"{self._base_url}/api/embed"
        data = self._post_json(url, body)
        vectors = data.get("embeddings")
        if not isinstance(vectors, list) or len(vectors) != len(texts):
            raise RuntimeError(
                f"Unexpected Ollama embed response from {url}: expected {len(texts)} vectors."
            )
        return [[float(x) for x in vec] for vec in vectors]

    def _post_json(self, url: str, body: bytes) -> dict:
        last_error: Exception | None = None
        for attempt in range(self._config.max_retries + 1):
            req = urllib.request.Request(
                url,
                data=body,
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            try:
                with urllib.request.urlopen(req, timeout=self._config.timeout_seconds) as resp:
                    return json.loads(resp.read().decode("utf-8"))
            except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
                last_error = exc
                if attempt < self._config.max_retries:
                    time.sleep(0.5 * (2**attempt))
        raise RuntimeError(f"Ollama embedding request to {url} failed after retries: {last_error}")
