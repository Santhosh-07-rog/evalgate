"""Local Ollama HTTP provider using Python stdlib urllib with retries."""

from __future__ import annotations

import json
import time
import urllib.error
import urllib.request

from evalgate.providers.base import GenerationResponse, approx_token_count, format_context_prompt
from evalgate.schemas import ProviderConfig, RetrievedChunk


class OllamaProvider:
    """Calls a local Ollama `/api/chat` endpoint (zero external SDK dependency)."""

    def __init__(self, config: ProviderConfig) -> None:
        self._config = config
        self._base_url = (config.base_url or "http://localhost:11434").rstrip("/")

    def generate(
        self,
        question: str,
        retrieved: list[RetrievedChunk],
        evidence_coverage: float,
    ) -> GenerationResponse:
        del evidence_coverage
        user_prompt = format_context_prompt(question, retrieved)
        payload = {
            "model": self._config.model,
            "stream": False,
            "options": {
                "temperature": self._config.temperature,
                "num_predict": self._config.max_tokens,
            },
            "messages": [
                {"role": "system", "content": self._config.system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }
        body = json.dumps(payload).encode("utf-8")
        url = f"{self._base_url}/api/chat"
        data = self._post_json(url, body)
        text = str(data.get("message", {}).get("content", "")).strip()
        prompt_tokens = int(data.get("prompt_eval_count") or approx_token_count(user_prompt))
        completion_tokens = int(data.get("eval_count") or approx_token_count(text))
        return GenerationResponse(
            text=text,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            model=self._config.model,
        )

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
        raise RuntimeError(f"Ollama request to {url} failed after retries: {last_error}")
