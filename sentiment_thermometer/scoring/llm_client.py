from __future__ import annotations
import json
from typing import Protocol, runtime_checkable


@runtime_checkable
class LLMClient(Protocol):
    def complete_json(self, messages: list[dict], schema_hint: str, *, max_retries: int) -> dict: ...


class ZhipuLLMClient:
    def __init__(self, api_key: str, model: str = "glm-4.6",
                 temperature: float = 0.1, base_url: str | None = None):
        self._api_key = api_key
        self._model = model
        self._temperature = temperature
        self._base_url = base_url

    def _call(self, messages: list[dict], response_format: dict) -> str:
        from zhipuai import ZhipuAI
        if self._base_url:
            client = ZhipuAI(api_key=self._api_key, base_url=self._base_url)
        else:
            client = ZhipuAI(api_key=self._api_key)
        resp = client.chat.completions.create(
            model=self._model, messages=messages,
            temperature=self._temperature, response_format=response_format,
        )
        return resp.choices[0].message.content

    def complete_json(self, messages: list[dict], schema_hint: str, *, max_retries: int = 2) -> dict:
        fmt = {"type": "json_object"}
        last_err = None
        for _ in range(max_retries + 1):
            raw = self._call(messages, fmt)
            try:
                obj = json.loads(raw)
                if isinstance(obj, dict):
                    return obj
                last_err = ValueError("not a JSON object")
            except (json.JSONDecodeError, ValueError) as e:
                last_err = e
        raise ValueError("LLM did not return valid JSON object after retries: %r" % (last_err,))


class FakeLLMClient:
    def __init__(self, payload: dict):
        self._payload = payload
        self.calls = 0

    def complete_json(self, messages: list[dict], schema_hint: str, *, max_retries: int = 2) -> dict:
        self.calls += 1
        return self._payload
