from datetime import datetime
from sentiment_thermometer.scoring.prompt import build_messages, SYSTEM_PROMPT, JSON_CONTRACT
from sentiment_thermometer.models import make_raw_item
from sentiment_thermometer.entity import Entity


def _items():
    return [
        make_raw_item(title="t1", text="净利润同比下降20%", url="u", source_type="news",
                      source_name="n", timestamp=datetime(2026, 7, 6)),
        make_raw_item(title="t2", text="股吧热议", url="u", source_type="social",
                      source_name="股吧", timestamp=datetime(2026, 7, 6)),
    ]


def test_build_messages_structure_and_content():
    msgs = build_messages(_items(), Entity("stock", "000001.SZ", "CN"))
    assert msgs[0]["role"] == "system" and msgs[1]["role"] == "user"
    sys_text = msgs[0]["content"]
    assert "不输出买卖建议" in sys_text
    assert "金融舆情分析师" in sys_text
    user_text = msgs[1]["content"]
    assert "净利润同比下降20%" in user_text
    assert "股吧热议" in user_text
    assert "social" in user_text and "news" in user_text


def test_items_are_indexed_in_order():
    msgs = build_messages(_items(), Entity("stock", "000001.SZ", "CN"))
    user_text = msgs[1]["content"]
    assert user_text.index("净利润同比下降20%") < user_text.index("股吧热议")


def test_contract_mentions_required_fields():
    for field in ("sentiment", "materiality", "event_type", "theme", "summary", "index"):
        assert field in JSON_CONTRACT
