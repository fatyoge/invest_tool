from __future__ import annotations
import math
from sentiment_thermometer.models import ScoredItem, EventCluster
from sentiment_thermometer.core._view import to_view


def source_credibility(source_type: str, cfg) -> float:
    return cfg.source_credibility.get(source_type, 0.4)


def recency_decay(item_ts, as_of, window, cfg) -> float:
    age_frac = window.age_fraction(item_ts, as_of)
    return math.exp(-cfg.recency_decay_lambda * age_frac)


def novelty(item, cfg) -> float:
    # 去重幸存者 = 1.0；事件聚类抗稀释来自 collapse + materiality=max 主导，novelty 保持 1.0
    return 1.0


def weight(item: ScoredItem | EventCluster, as_of, window, cfg) -> float:
    v = to_view(item)
    return (
        v.materiality
        * source_credibility(v.source_type, cfg)
        * recency_decay(v.timestamp, as_of, window, cfg)
        * novelty(item, cfg)
    )
