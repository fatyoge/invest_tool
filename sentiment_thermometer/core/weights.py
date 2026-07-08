from __future__ import annotations
import math
from sentiment_thermometer.models import ScoredItem


def source_credibility(source_type: str, cfg) -> float:
    return cfg.source_credibility.get(source_type, 0.4)


def recency_decay(item_ts, as_of, window, cfg) -> float:
    age_frac = window.age_fraction(item_ts, as_of)
    return math.exp(-cfg.recency_decay_lambda * age_frac)


def novelty(item, cfg) -> float:
    # 去重幸存者 = 1.0（前置 prep 已剔除转载）；预留接口给事件聚类 novelty
    return 1.0


def weight(item: ScoredItem, as_of, window, cfg) -> float:
    return (
        item.materiality
        * source_credibility(item.raw.source_type, cfg)
        * recency_decay(item.raw.timestamp, as_of, window, cfg)
        * novelty(item, cfg)
    )
