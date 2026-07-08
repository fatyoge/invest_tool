from __future__ import annotations
from pydantic import BaseModel, Field
from sentiment_thermometer.models import EventType, Theme


class ItemScore(BaseModel):
    index: int = Field(ge=0)
    sentiment: float = Field(ge=-1.0, le=1.0)
    materiality: float = Field(ge=0.0, le=1.0)
    event_type: EventType
    theme: Theme
    entities_mentioned: list[str] = Field(default_factory=list)
    summary: str = ""
    confidence: float = Field(ge=0.0, le=1.0)


class BatchScore(BaseModel):
    items: list[ItemScore]
