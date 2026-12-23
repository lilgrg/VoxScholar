"""Ollama local LLM adapter over HTTP using ``httpx``."""

from __future__ import annotations

import json
from collections.abc import AsyncIterator

import httpx


class OllamaLLMProvider:
    """Calls a local Ollama ``/api/generate`` endpoint behind ``LLMProvider``."""

    def __init__(
        self,
        *,
        base_url: str = "http://localhost:11434",
        model_name: str = "qwen2.5:14b-instruct",
        timeout_s: float = 30.0,
    ) -> None:
        self._base_url = base_url.rstrip("/")
        self._model_name = model_name
        self._timeout_s = timeout_s

    @property
    def model_name(self) -> str:
        return self._model_name

    async def generate(
        self,
        prompt: str,
        *,
        system_prompt: str | None = None,
        temperature: float = 0.0,
        max_tokens: int | None = None,
        json_mode: bool = False,
    ) -> str:
        payload: dict[str, object] = {
            "model": self._model_name,
            "prompt": prompt,
            "stream": False,
            "options": {"temperature": temperature},
        }
        if system_prompt:
            payload["system"] = system_prompt
        if max_tokens is not None:
            payload["options"] = {"temperature": temperature, "num_predict": max_tokens}
        if json_mode:
            payload["format"] = "json"
        async with httpx.AsyncClient(timeout=self._timeout_s) as client:
            resp = await client.post(f"{self._base_url}/api/generate", json=payload)
            resp.raise_for_status()
            return str(resp.json().get("response", "")).strip()

    async def stream(
        self,
        prompt: str,
        *,
        system_prompt: str | None = None,
        temperature: float = 0.0,
    ) -> AsyncIterator[str]:
        payload: dict[str, object] = {
            "model": self._model_name,
            "prompt": prompt,
            "stream": True,
            "options": {"temperature": temperature},
        }
        if system_prompt:
            payload["system"] = system_prompt
        async with (
            httpx.AsyncClient(timeout=self._timeout_s) as client,
            client.stream("POST", f"{self._base_url}/api/generate", json=payload) as resp,
        ):
            resp.raise_for_status()
            async for line in resp.aiter_lines():
                if not line:
                    continue
                data = json.loads(line)
                piece = data.get("response", "")
                if piece:
                    yield str(piece)
