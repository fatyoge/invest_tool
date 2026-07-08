from sentiment_thermometer.adapters.cn._columns import parse_cn_ref, pick


def test_parse_cn_ref():
    assert parse_cn_ref("000001.SZ") == ("000001", "深证")
    assert parse_cn_ref("600000.SH") == ("600000", "沪证")
    assert parse_cn_ref("430047.BJ") == ("430047", "北证")
    assert parse_cn_ref("000001") == ("000001", "深证")  # 无后缀默认深证


def test_pick_first_matching_candidate():
    row = {"新闻标题": "A", "内容": "B"}
    assert pick(row, ["新闻标题", "标题"]) == "A"
    assert pick(row, ["新闻内容", "内容"]) == "B"
    assert pick(row, ["不存在"], default="x") == "x"
