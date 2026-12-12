"""Turn a transcript into structured minutes with an LLM."""

import json
import re
from typing import Protocol

from pydantic import ValidationError

from .llm import LLMError
from .schema import LANGUAGE_NAMES, Minutes, Segment

# Groq's free tier allows about 8,000 tokens a minute; splitting long meetings arrives in Phase 4.
MAX_TRANSCRIPT_CHARS = 20000


class ChatModel(Protocol):
    def complete(self, system: str, user: str, json_mode: bool = True) -> str: ...


SYSTEM_PROMPT = """You write meeting minutes from a transcript of an Indian meeting where people mix Hindi and English.
Each transcript line looks like: [id] SPEAKER (mm:ss): text

Write the minutes in {language_name}.
Reply with one JSON object only, with exactly these keys:
- "summary": 2-5 sentences on what the meeting covered
- "decisions": list of decisions that were actually agreed
- "action_items": list of objects {{"task": str, "owner": str or null, "deadline": str or null, "segment_ids": [ids of the lines where this task was said]}}
- "open_questions": list of questions left unresolved

Rules:
- Use only what is in the transcript. Never invent decisions, tasks, owners or deadlines.
- If there are no decisions, action items or open questions, use an empty list.
- If an owner or deadline is not stated, use null.
- Use the speaker labels as owners unless a name is said."""


def format_transcript(segments: list[Segment]) -> str:
    return "\n".join(
        f"[{s.id}] {s.speaker} ({int(s.start) // 60:02d}:{int(s.start) % 60:02d}): {s.text}" for s in segments
    )


def parse_minutes(text: str, language: str, valid_ids: set[int]) -> Minutes:
    """Parse the LLM's JSON reply. Raises ValueError if it is not valid minutes."""
    cleaned = re.sub(r"^\s*```(?:json)?\s*|\s*```\s*$", "", text.strip())
    data = json.loads(cleaned)
    if not isinstance(data, dict):
        raise ValueError("reply is not a JSON object")
    for item in data.get("action_items") or []:
        if isinstance(item, dict):
            item["segment_ids"] = [i for i in item.get("segment_ids") or [] if i in valid_ids]
    data["language"] = language
    return Minutes.model_validate(data)


def generate_minutes(segments: list[Segment], llm: ChatModel, language: str = "en") -> Minutes:
    transcript = format_transcript(segments)
    if len(transcript) > MAX_TRANSCRIPT_CHARS:
        raise LLMError("This transcript is too long for one request. Try a recording under about 20 minutes.")

    system = SYSTEM_PROMPT.format(language_name=LANGUAGE_NAMES[language])
    valid_ids = {s.id for s in segments}
    user = transcript
    wrong_script = False
    for _attempt in range(2):
        reply = llm.complete(system, user)
        try:
            minutes = parse_minutes(reply, language, valid_ids)
        except (ValueError, ValidationError):  # json.JSONDecodeError is a ValueError
            continue
        if language in DEVANAGARI_LANGUAGES and not _mostly_devanagari(minutes.summary):
            wrong_script = True
            user = transcript + f"\n\nReminder: write every value in {LANGUAGE_NAMES[language]}, not English."
            continue
        return minutes
    if wrong_script:
        name = LANGUAGE_NAMES[language].split(" written")[0]
        raise LLMError(f"The model did not write the minutes in {name}. Please try again.")
    raise LLMError("The minutes could not be read from the model's reply. Please try again.")


DEVANAGARI_LANGUAGES = {"hi", "sa"}


def _mostly_devanagari(text: str) -> bool:
    letters = [c for c in text if c.isalpha()]
    deva = sum(0x0900 <= ord(c) <= 0x097F for c in letters)
    return bool(letters) and deva / len(letters) >= 0.5
