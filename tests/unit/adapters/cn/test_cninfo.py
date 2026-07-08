from datetime import datetime
import pandas as pd
from sentiment_thermometer.adapters.cn.cninfo import CninfoAdapter
from sentiment_thermometer.entity import Entity, TimeWindow


def test_cninfo_fetcher_receives_code_market_daterange():
    seen = {}
    def fake(code, market, start, end):
        seen.update(code=code, market=market, start=start, end=end)
        return pd.DataFrame([{"公告标题": "关于收到立案调查通知的公告",
                              "公告时间": "2026-07-05 09:30:00"}])
    ad = CninfoAdapter(fetcher=fake)
    out = ad.fetch(Entity("stock", "000001.SZ", "CN"), TimeWindow(days=7),
                   datetime(2026, 7, 7, 12, 0))
    assert seen == {"code": "000001", "market": "深证", "start": "20260630", "end": "20260707"}
    assert len(out) == 1
    assert out[0].title.startswith("关于收到立案调查")
    assert out[0].source_type == "official"
    assert out[0].source_name == "巨潮资讯"


def test_cninfo_uses_sh_market_for_sh_ref():
    seen = {}
    def fake(code, market, start, end):
        seen["market"] = market
        return pd.DataFrame([])
    ad = CninfoAdapter(fetcher=fake)
    ad.fetch(Entity("stock", "600000.SH", "CN"), TimeWindow(days=7),
             datetime(2026, 7, 7, 12, 0))
    assert seen["market"] == "沪证"
