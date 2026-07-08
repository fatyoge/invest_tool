from datetime import datetime
from sentiment_thermometer.scoring.llm_scorer import score, _chunk_by_token
from sentiment_thermometer.scoring.llm_client import FakeLLMClient
from sentiment_thermometer.entity import Entity
from sentiment_thermometer.models import make_raw_item, Theme, EventType
from sentiment_thermometer.config import default_config


def _item(t):
    return make_raw_item(title=t, text=t, url="u", source_type="news",
                         source_name="n", timestamp=datetime(2026, 7, 6))


def test_score_maps_payload_to_scored_items_aligned_by_index():
    items = [_item("业绩大增"), _item("被立案调查")]
    payload = {"items": [
        {"index": 0, "sentiment": 0.8, "materiality": 0.7, "event_type": "earnings",
         "theme": "financials", "entities_mentioned": ["X"], "summary": "增", "confidence": 0.9},
        {"index": 1, "sentiment": -0.9, "materiality": 0.95, "event_type": "regulatory",
         "theme": "operations", "entities_mentioned": ["X"], "summary": "立案", "confidence": 0.95},
    ]}
    out = score(items, Entity("stock", "000001.SZ", "CN"), FakeLLMClient(payload), default_config())
    assert len(out) == 2
    assert out[0].sentiment == 0.8 and out[0].event_type == EventType.EARNINGS
    assert out[1].sentiment == -0.9 and out[1].theme == Theme.OPERATIONS


def test_score_skips_items_the_model_dropped():
    items = [_item("a"), _item("b"), _item("c")]
    payload = {"items": [
        {"index": 0, "sentiment": 0.1, "materiality": 0.2, "event_type": "macro",
         "theme": "market", "confidence": 0.5},
        {"index": 2, "sentiment": -0.1, "materiality": 0.2, "event_type": "macro",
         "theme": "market", "confidence": 0.5},
    ]}
    out = score(items, Entity("stock", "000001.SZ", "CN"), FakeLLMClient(payload), default_config())
    assert [s.raw.title for s in out] == ["a", "c"]


def test_score_chunks_by_token_budget():
    items = [_item("x" * 200) for _ in range(5)]   # 每条约 100 token
    payload = {"items": []}
    client = FakeLLMClient(payload)
    cfg = default_config()
    cfg.llm_batch_token_budget = 250  # 强制每批约 2 条 -> 至少 3 批
    score(items, Entity("stock", "000001.SZ", "CN"), client, cfg)
    assert client.calls >= 3


def test_chunk_by_token_single_when_small():
    items = [_item("短")]
    assert _chunk_by_token(items, 6000) == [items]


def test_score_empty_items_no_call():
    client = FakeLLMClient({"items": []})
    assert score([], Entity("stock", "000001.SZ", "CN"), client, default_config()) == []
    assert client.calls == 0
