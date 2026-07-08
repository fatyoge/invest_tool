from __future__ import annotations
from sentiment_thermometer.models import RawItem, ScoredItem, make_scored_item
from sentiment_thermometer.scoring.prompt import build_messages, JSON_CONTRACT
from sentiment_thermometer.scoring.schema import BatchScore


def _chunk_by_token(items: list[RawItem], budget: int) -> list[list[RawItem]]:
    batches: list[list[RawItem]] = []
    cur: list[RawItem] = []
    cur_len = 0
    for it in items:
        ln = len(it.text or "") // 2 + 16   # 中文粗估 ~2 char/token
        if cur and cur_len + ln > budget:
            batches.append(cur)
            cur = []
            cur_len = 0
        cur.append(it)
        cur_len += ln
    if cur:
        batches.append(cur)
    return batches


def _score_batch(batch: list[RawItem], entity, client, cfg) -> list[ScoredItem]:
    messages = build_messages(batch, entity)
    payload = client.complete_json(messages, schema_hint=JSON_CONTRACT, max_retries=cfg.llm_max_retries)
    parsed = BatchScore.model_validate(payload)
    by_index = {it.index: it for it in parsed.items}
    out: list[ScoredItem] = []
    for i, raw in enumerate(batch):
        sc = by_index.get(i)
        if sc is None:
            continue
        out.append(make_scored_item(
            raw=raw, sentiment=sc.sentiment, materiality=sc.materiality,
            event_type=sc.event_type, theme=sc.theme,
            entities_mentioned=sc.entities_mentioned, summary=sc.summary,
            confidence=sc.confidence,
        ))
    return out


def score(items: list[RawItem], entity, client, cfg) -> list[ScoredItem]:
    if not items:
        return []
    out: list[ScoredItem] = []
    for batch in _chunk_by_token(items, cfg.llm_batch_token_budget):
        out.extend(_score_batch(batch, entity, client, cfg))
    return out
