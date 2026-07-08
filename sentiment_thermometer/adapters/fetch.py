from __future__ import annotations
import time
from sentiment_thermometer.adapters.base import SourceAdapter
from sentiment_thermometer.adapters.retry import TTLCache, fetch_with_resilience
from sentiment_thermometer.adapters.cn.eastmoney_news import EastmoneyNewsAdapter
from sentiment_thermometer.adapters.cn.cninfo import CninfoAdapter
from sentiment_thermometer.models import RawItem


def default_registry() -> dict[str, SourceAdapter]:
    return {
        "cn.eastmoney_news": EastmoneyNewsAdapter(),
        "cn.cninfo": CninfoAdapter(),
    }


def cache_key(source_key: str, entity_ref: str, window, as_of) -> str:
    end = window.end_date(as_of.date()).isoformat()
    return f"{source_key}|{entity_ref}|{window.days}|{end}"


def fetch_all(entity, queries, window, as_of, *,
              registry: dict[str, SourceAdapter], cache: TTLCache, cfg,
              sleep=time.sleep) -> list[RawItem]:
    out: list[RawItem] = []
    for q in queries:
        adapter = registry.get(q.source_key)
        if adapter is None:
            continue
        key = cache_key(q.source_key, entity.ref, window, as_of)
        items = fetch_with_resilience(
            adapter, entity, window, as_of,
            cache=cache, cache_key=key,
            backoff_seconds=cfg.retry_backoff_seconds, sleep=sleep,
        )
        out.extend(items)
    return out
