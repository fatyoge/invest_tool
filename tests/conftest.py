import pytest
from datetime import datetime
from sentiment_thermometer.config import Config, default_config


@pytest.fixture
def as_of() -> datetime:
    return datetime(2026, 7, 7, 12, 0, 0)


@pytest.fixture
def cfg() -> Config:
    return default_config()
