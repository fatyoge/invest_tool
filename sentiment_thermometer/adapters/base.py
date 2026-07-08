from __future__ import annotations
from typing import Protocol, runtime_checkable
from sentiment_thermometer.models import RawItem


@runtime_checkable
class SourceAdapter(Protocol):
    market: str
    source_type: str
    key: str
    def fetch(self, entity, window, as_of) -> list[RawItem]: ...


class FakeAdapter:
    """内存适配器：返回构造时注入的 items，供编排/端到端测试复用。"""
    def __init__(self, items: list[RawItem], *, key: str = "fake",
                 source_type: str = "news", market: str = "CN"):
        self._items = list(items)
        self.key = key
        self.source_type = source_type
        self.market = market

    def fetch(self, entity, window, as_of) -> list[RawItem]:
        return list(self._items)
