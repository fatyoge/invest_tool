from datetime import datetime
from sentiment_thermometer.prep.normalize import normalize_text, normalize_items
from sentiment_thermometer.models import make_raw_item


def test_normalize_fullwidth_and_whitespace():
    assert normalize_text("  业绩大增５０％ ， 如期。\n ") == "业绩大增50%, 如期."


def test_normalize_empty():
    assert normalize_text("") == "" and normalize_text(None) == ""


def test_normalize_items_returns_cleaned_copies():
    src = make_raw_item(title="  标题１ ", text="  正文\t１２３ ",
                        url="u", source_type="news", source_name="n",
                        timestamp=datetime(2026, 7, 6))
    out = normalize_items([src])
    assert len(out) == 1
    assert out[0].title == "标题1"
    assert out[0].text == "正文 123"
    assert out[0].url == "u"  # 其余字段不变
