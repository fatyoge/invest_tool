from __future__ import annotations
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from typing import Optional


# (source_key, advisory source_type)；适配器最终按行决定真实 source_type
STOCK_CN_SOURCES: tuple[tuple[str, str], ...] = (
    ("cn.eastmoney_news", "news"),
    ("cn.cninfo", "official"),
)


@dataclass(frozen=True)
class Entity:
    kind: str          # "stock" | "sector" | "market"
    ref: str           # stock: "000001.SZ"；sector: 板块代码；market: "A_SHARE"
    market: str        # "CN" | "US" | "KR"


@dataclass(frozen=True)
class TimeWindow:
    days: int
    end: Optional[date] = None     # None => 以 as_of 当日为终点

    def end_date(self, as_of: date) -> date:
        return self.end if self.end is not None else as_of

    def start_date(self, as_of: date) -> date:
        return self.end_date(as_of) - timedelta(days=self.days)

    def age_fraction(self, item_ts: datetime, as_of: datetime) -> float:
        span = max(self.days, 1) * 86400.0
        return max(0.0, (as_of - item_ts).total_seconds()) / span


@dataclass(frozen=True)
class SourceQuery:
    source_key: str       # e.g. "cn.eastmoney_news"
    source_type: str      # advisory: "news"|"social"|"official"
    entity_ref: str       # 原始 ref，交适配器自行解析


def resolve(entity: Entity, window: TimeWindow, as_of: datetime, cfg) -> list[SourceQuery]:
    """实体无关层不知道任何市场细节；只对 stock/market=CN 产出标准 source_key 列表。"""
    if entity.kind == "stock" and entity.market == "CN":
        return [SourceQuery(source_key=k, source_type=t, entity_ref=entity.ref)
                for k, t in STOCK_CN_SOURCES]
    if entity.kind in ("sector", "market"):
        raise NotImplementedError(f"{entity.kind} entity resolution: phase 7")
    if entity.market != "CN":
        raise NotImplementedError(f"market={entity.market} adapters: phase 7")
    raise ValueError(f"unsupported entity: {entity}")
