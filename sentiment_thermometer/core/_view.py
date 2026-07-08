from __future__ import annotations
from dataclasses import dataclass
from datetime import datetime
from sentiment_thermometer.models import ScoredItem, EventCluster, Theme


@dataclass(frozen=True)
class AggView:
    """aggregate/weights 对「打分条目」的统一扁平视图。

    ScoredItem 与 EventCluster 形状不同（前者嵌套 .raw.*，后者扁平），
    to_view 把两者归一到这里，使聚合核心不必关心输入是单条还是聚类。
    """
    sentiment: float
    materiality: float
    theme: Theme
    source_type: str
    timestamp: datetime
    summary: str
    title: str


def to_view(item) -> AggView:
    if isinstance(item, EventCluster):
        # 聚类：recency 用 last_seen（最新报道 = 事件仍新鲜），避免长跨度事件被过度衰减
        return AggView(
            sentiment=item.sentiment, materiality=item.materiality, theme=item.theme,
            source_type=item.source_type, timestamp=item.last_seen,
            summary=item.summary, title=item.title,
        )
    # ScoredItem
    return AggView(
        sentiment=item.sentiment, materiality=item.materiality, theme=item.theme,
        source_type=item.raw.source_type, timestamp=item.raw.timestamp,
        summary=item.summary, title=item.raw.title,
    )
