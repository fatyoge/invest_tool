from datetime import datetime
import pandas as pd
from sentiment_thermometer.adapters.cn.eastmoney_news import EastmoneyNewsAdapter
from sentiment_thermometer.entity import Entity, TimeWindow


def _df(rows):
    return pd.DataFrame(rows)


def test_fetch_maps_rows_and_classifies_source():
    rows = [
        {"新闻标题": "净利润大增", "新闻内容": "公司净利润同比增长30%",
         "发布时间": "2026-07-06 10:00:00", "文章来源": "东方财富网", "新闻链接": "http://a"},
        {"新闻标题": "散户热议", "新闻内容": "股吧讨论热烈",
         "发布时间": "2026-07-06 11:00:00", "文章来源": "股吧", "新闻链接": "http://b"},
        {"新闻标题": "过期新闻", "新闻内容": "x",
         "发布时间": "2026-06-01 09:00:00", "文章来源": "新华财经", "新闻链接": "http://c"},
    ]
    ad = EastmoneyNewsAdapter(fetcher=lambda code: _df(rows))
    out = ad.fetch(Entity("stock", "000001.SZ", "CN"), TimeWindow(days=7),
                   datetime(2026, 7, 7, 12, 0))
    # 过期那条（6-01）落在 7 天窗外被过滤
    assert [x.title for x in out] == ["净利润大增", "散户热议"]
    assert out[0].source_type == "news"
    assert out[1].source_type == "social"
    assert out[0].timestamp == datetime(2026, 7, 6, 10, 0, 0)
    assert out[0].url == "http://a"


def test_fetch_handles_unparseable_time():
    rows = [{"新闻标题": "坏时间", "内容": "x", "发布时间": "不是日期", "文章来源": "n"}]
    ad = EastmoneyNewsAdapter(fetcher=lambda code: _df(rows))
    out = ad.fetch(Entity("stock", "000001.SZ", "CN"), TimeWindow(days=30),
                   datetime(2026, 7, 7))
    assert out == []  # 时间解析失败 -> 跳过


def test_key_and_metadata():
    ad = EastmoneyNewsAdapter(fetcher=lambda code: _df([]))
    assert ad.key == "cn.eastmoney_news" and ad.market == "CN" and ad.source_type == "news"
