# -*- coding: utf-8 -*-
from datetime import datetime
from sentiment_thermometer.prep.dedup import shingles, jaccard, dedup_items
from sentiment_thermometer.models import make_raw_item


def _item(title):
    return make_raw_item(title=title, text=title, url="u", source_type="news",
                         source_name="n", timestamp=datetime(2026, 7, 6))


def test_shingles_and_jaccard():
    assert shingles("业绩大增50", 4) == frozenset({"业绩大增", "绩大增5", "大增50"})
    assert jaccard(shingles("业绩大增50", 4), shingles("业绩大增50", 4)) == 1.0
    assert jaccard(frozenset(), frozenset()) == 0.0


def test_dedup_removes_exact_and_near_duplicates():
    items = [
        _item("平安银行上半年净利润同比增长20%"),
        _item("平安银行上半年净利润同比增长20%"),               # 精确重复
        _item("【转载】平安银行上半年净利润同比增长20%"),        # 近邻转载
        _item("某公司被立案调查"),                              # 不同事件
    ]
    out = dedup_items(items, jaccard_threshold=0.75, k=4)
    titles = [x.title for x in out]
    assert titles == ["平安银行上半年净利润同比增长20%", "某公司被立案调查"]


def test_dedup_empty_titles_are_kept():
    items = [_item(""), _item(""), _item("唯一标题")]
    out = dedup_items(items, jaccard_threshold=0.8, k=4)
    assert len(out) == 3  # 空标题不参与去重，各自保留


def test_dedup_empty_list():
    assert dedup_items([]) == []
