from __future__ import annotations
import os
from datetime import datetime
from sentiment_thermometer.config import Config, default_config
from sentiment_thermometer.entity import Entity, TimeWindow, resolve
from sentiment_thermometer.adapters.fetch import default_registry, fetch_all
from sentiment_thermometer.adapters.retry import TTLCache
from sentiment_thermometer.prep.normalize import normalize_items
from sentiment_thermometer.prep.dedup import dedup_items
from sentiment_thermometer.scoring.llm_client import LLMClient, ZhipuLLMClient
from sentiment_thermometer.scoring.llm_scorer import score
from sentiment_thermometer.core.aggregate import aggregate
from sentiment_thermometer.cluster.event_cluster import cluster_events
from sentiment_thermometer.models import Temperature


def _default_llm_client(cfg: Config) -> LLMClient:
    key = os.environ.get(cfg.llm_api_key_env, "")
    return ZhipuLLMClient(api_key=key, model=cfg.llm_model, temperature=cfg.llm_temperature)


def read(entity: Entity, window: TimeWindow | None = None, *,
         cfg: Config | None = None, llm_client: LLMClient | None = None,
         as_of: datetime | None = None, registry=None, cache=None) -> Temperature:
    cfg = cfg or default_config()
    if as_of is None:
        as_of = datetime.now()            # 模块内唯一允许的取时点
    window = window or TimeWindow(days=cfg.window_default_days)
    registry = registry if registry is not None else default_registry()
    cache = cache or TTLCache(ttl_seconds=cfg.cache_ttl_seconds)
    if llm_client is None:
        llm_client = _default_llm_client(cfg)

    queries = resolve(entity, window, as_of, cfg)
    raws = fetch_all(entity, queries, window, as_of,
                     registry=registry, cache=cache, cfg=cfg)
    raws = normalize_items(raws)
    raws = dedup_items(raws, jaccard_threshold=cfg.dedup_jaccard_threshold, k=cfg.dedup_shingle_k)
    scored = score(raws, entity, llm_client, cfg)
    inputs = cluster_events(scored, cfg) if cfg.cluster_enabled else scored
    return aggregate(inputs, entity=entity, window=window, as_of=as_of, cfg=cfg)
