"""OpenAI-compatible chat completions provider (OpenAI, Gemini, Groq, vLLM, etc.)."""

from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request

from evalgate.providers.base import GenerationResponse, approx_token_count, format_context_prompt
from evalgate.schemas import ProviderConfig, RetrievedChunk

_RETRYABLE_STATUSES = {429, 500, 502, 503, 504}


class OpenAICompatProvider:
    """Calls any `/chat/completions` endpoint using stdlib urllib with exponential backoff."""

    def __init__(self, config: ProviderConfig) -> None:
        self._config = config
        self._base_url = (config.base_url or "https://api.openai.com/v1").rstrip("/")
        api_key = os.environ.get(config.api_key_env, "").strip()
        if not api_key:
            raise OSError(
                f"Missing API key in environment variable '{config.api_key_env}' "
                f"for provider '{config.kind}'."
            )
        self._api_key = api_key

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
            "temperature": self._config.temperature,
            "max_tokens": self._config.max_tokens,
            "messages": [
                {"role": "system", "content": self._config.system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }
        body = json.dumps(payload).encode("utf-8")
        url = f"{self._base_url}/chat/completions"
        data = self._post_json(url, body)

        choices = data.get("choices") or []
        if not choices:
            raise RuntimeError(f"Empty choices in response from {self._base_url}")
        text = str(choices[0].get("message", {}).get("content", "")).strip()
        usage = data.get("usage") or {}
        prompt_tokens = int(usage.get("prompt_tokens") or approx_token_count(user_prompt))
        completion_tokens = int(usage.get("completion_tokens") or approx_token_count(text))
        return GenerationResponse(
            text=text,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            model=str(data.get("model") or self._config.model),
        )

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
                    raise RuntimeError(
                        f"HTTP {exc.code} from {self._base_url}/chat/completions"
                    ) from exc
                time.sleep(0.5 * (2**attempt))
            except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
                last_error = exc
                if attempt >= self._config.max_retries:
                    break
                time.sleep(0.5 * (2**attempt))
        raise RuntimeError(f"Request to {self._base_url} failed after retries: {last_error}")
