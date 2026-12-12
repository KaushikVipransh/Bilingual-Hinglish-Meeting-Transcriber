"""Data types shared by every part of the pipeline."""

from typing import Literal

from pydantic import BaseModel, Field, model_validator

Language = Literal["en", "hinglish", "hi", "sa"]

LANGUAGE_NAMES: dict[str, str] = {
    "en": "English",
    "hinglish": "Hinglish written in Roman script",
    "hi": "Hindi written in Devanagari script",
    "sa": "Sanskrit written in Devanagari script",
}


class Segment(BaseModel):
    """One stretch of speech: who spoke, when, and what was said."""

    id: int
    start: float
    end: float
    speaker: str = "SPEAKER_00"
    text: str

    @model_validator(mode="after")
    def _end_not_before_start(self):
        if self.end < self.start:
            raise ValueError(f"segment {self.id}: end {self.end} is before start {self.start}")
        return self


class ActionItem(BaseModel):
    task: str
    owner: str | None = None
    deadline: str | None = None
    segment_ids: list[int] = Field(default_factory=list)


class Minutes(BaseModel):
    language: Language
    summary: str
    decisions: list[str] = Field(default_factory=list)
    action_items: list[ActionItem] = Field(default_factory=list)
    open_questions: list[str] = Field(default_factory=list)
