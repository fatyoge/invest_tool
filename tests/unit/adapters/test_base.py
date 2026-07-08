from datetime import datetime
from sentiment_thermometer.adapters.base import FakeAdapter, SourceAdapter
from sentiment_thermometer.entity import Entity, TimeWindow
from sentiment_thermometer.models import make_raw_item


def test_fake_adapter_returns_injected_items():
    items = [make_raw_item(title="t", text="t", url="u", source_type="news",
                           source_name="n", timestamp=datetime(2026, 7, 6), lang="zh")]
    ad = FakeAdapter(items)
    assert isinstance(ad, SourceAdapter)
    out = ad.fetch(Entity("stock", "000001.SZ", "CN"), TimeWindow(days=7),
                   datetime(2026, 7, 7))
    assert out == items


def test_fake_adapter_metadata():
    ad = FakeAdapter([], key="cn.fake", source_type="news", market="CN")
    assert ad.key == "cn.fake" and ad.source_type == "news" and ad.market == "CN"
