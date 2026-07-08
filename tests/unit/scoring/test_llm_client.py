import sys
import pytest
from sentiment_thermometer.scoring.llm_client import LLMClient, ZhipuLLMClient, FakeLLMClient


def test_fake_client_returns_payload_and_counts():
    c = FakeLLMClient({"items": [{"index": 0}]})
    assert isinstance(c, LLMClient)
    assert c.complete_json([{"role": "user", "content": "x"}], "hint", max_retries=0) == {"items": [{"index": 0}]}
    assert c.calls == 1


def test_zhipu_complete_json_parses_from_call(monkeypatch):
    c = ZhipuLLMClient(api_key="k", model="glm-4.6", temperature=0.1)
    monkeypatch.setattr(c, "_call", lambda messages, response_format: '{"a": 1}')
    assert c.complete_json([{"role": "user", "content": "x"}], "hint", max_retries=0) == {"a": 1}


def test_zhipu_complete_json_retries_on_bad_json(monkeypatch):
    seq = iter(['not json', '{"a": 1}'])
    c = ZhipuLLMClient(api_key="k")
    monkeypatch.setattr(c, "_call", lambda messages, response_format: next(seq))
    assert c.complete_json([{"role": "user", "content": "x"}], "hint", max_retries=2) == {"a": 1}


def test_zhipu_call_uses_sdk_with_json_format(monkeypatch):
    sink = {}

    class FakeResp:
        def __init__(self, content):
            m = type("M", (), {"content": content})()
            self.choices = [type("C", (), {"message": m})()]

    class FakeZhipuAI:
        def __init__(self, api_key=None, base_url=None):
            class Completions:
                def create(self, **kwargs):
                    sink.update(kwargs)
                    return FakeResp('{"ok": true}')
            self.chat = type("Chat", (), {"completions": Completions()})()

    import types
    mod = types.ModuleType("zhipuai")
    mod.ZhipuAI = FakeZhipuAI
    monkeypatch.setitem(sys.modules, "zhipuai", mod)

    c = ZhipuLLMClient(api_key="k", model="glm-4.6", temperature=0.1)
    obj = c.complete_json([{"role": "user", "content": "x"}], "hint", max_retries=0)
    assert obj == {"ok": True}
    assert sink["model"] == "glm-4.6"
    assert sink["temperature"] == 0.1
    assert sink["response_format"] == {"type": "json_object"}
