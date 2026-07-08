import pytest
from pydantic import ValidationError
from sentiment_thermometer.scoring.schema import ItemScore, BatchScore


def test_parse_valid_item():
    it = ItemScore.model_validate({
        "index": 0, "sentiment": 0.8, "materiality": 0.9,
        "event_type": "earnings", "theme": "financials",
        "entities_mentioned": ["平安银行"], "summary": "业绩大增",
        "confidence": 0.9,
    })
    assert it.sentiment == 0.8 and it.theme.value == "financials"


def test_reject_out_of_range_sentiment():
    with pytest.raises(ValidationError):
        ItemScore.model_validate({
            "index": 0, "sentiment": 5.0, "materiality": 0.5,
            "event_type": "earnings", "theme": "financials", "confidence": 0.5,
        })


def test_reject_unknown_event_type():
    with pytest.raises(ValidationError):
        ItemScore.model_validate({
            "index": 0, "sentiment": 0.0, "materiality": 0.5,
            "event_type": "made_up", "theme": "financials", "confidence": 0.5,
        })


def test_batch_score_validates_list():
    b = BatchScore.model_validate({"items": [
        {"index": 0, "sentiment": 0.1, "materiality": 0.2, "event_type": "macro",
         "theme": "market", "confidence": 0.5},
    ]})
    assert len(b.items) == 1
