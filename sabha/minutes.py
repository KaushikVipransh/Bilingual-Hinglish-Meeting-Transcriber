"""Turn a transcript into structured minutes with an LLM."""

import json
import logging
import re
from typing import Protocol

from pydantic import ValidationError

from .llm import LLMError
from .schema import LANGUAGE_NAMES, Minutes, Segment

log = logging.getLogger(__name__)

# Groq's free tier allows about 8,000 tokens a minute. Devanagari text costs more tokens per
# character than Roman text, so a piece is kept to 10,000 characters (about 10 minutes of talk).
# Longer meetings are split into pieces, each piece is summarised in English, and one more call
# merges the pieces into minutes in the chosen language.
PIECE_CHARS = 10000


class ChatModel(Protocol):
    def complete(self, system: str, user: str, json_mode: bool = True) -> str: ...


SYSTEM_PROMPT = """You write meeting minutes from a transcript of an Indian meeting where people mix Hindi and English.
Each transcript line looks like: [id] SPEAKER (mm:ss): text

Write the minutes in {language_name}.{language_rule}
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

MERGE_PROMPT = """You combine partial minutes of one long Indian meeting into the final minutes.
You get the minutes of each part of the meeting, in order, as JSON, written in English. Each action item lists the ids of the transcript lines where it was said.

Write the final minutes in {language_name}: translate every summary, decision, task, deadline and question into it.{language_rule}
Reply with one JSON object only, with exactly these keys:
- "summary": 3-6 sentences on what the whole meeting covered
- "decisions": list of decisions that were actually agreed
- "action_items": list of objects {{"task": str, "owner": str or null, "deadline": str or null, "segment_ids": [line ids]}}
- "open_questions": list of questions left unresolved

Rules:
- Use only what is in the partial minutes. Never invent decisions, tasks, owners or deadlines.
- When two parts give the same task, list it once and keep the segment_ids of both.
- Keep every other task, with its segment_ids copied exactly.
- Drop an open question if a later part answers it.
- Keep names, numbers and dates exactly as given.
- If an owner or deadline is not stated, use null."""


# Long Sanskrit minutes once came out in Hindi (23 Dec 2026, a 30-minute meeting): Devanagari, so the
# script check passed. Common Hindi words made up 28-37% of the words of Hindi minutes and 0-0.8% of
# Sanskrit ones, so more than 10% means Hindi.
LANGUAGE_RULES = {
    "sa": (
        "\nWrite real Sanskrit, not Hindi: use Sanskrit word forms and verb endings (for example अस्ति, सन्ति, "
        "कृतवान्, निर्णीतम्, करिष्यति, कर्तव्यम्) and never Hindi words such as है, में, की, का, के, को, से, ने, किया, "
        "जाएगा. Keep names and technical terms as they are."
    ),
}
HINDI_WORDS = frozenset(
    "है हैं था थे थी हो होगा होगी होंगे में की का के को से ने और भी नहीं यह वह किया किए गई गया गए गयी जाएगा जाएगी "
    "जाएंगे जायेगा करना करें करेंगे करने करते कर रहा रही रहे लिए लिये पर तक एक साथ बाद हुई हुआ हुए दिया दी".split()
)
MAX_HINDI_SHARE = 0.10


def hindi_word_share(text: str) -> float:
    """Share of the Devanagari words in text that are common Hindi words not used in Sanskrit."""
    words = re.findall(r"[\u0900-\u097F]+", text)
    return sum(w in HINDI_WORDS for w in words) / len(words) if words else 0.0


def _prompt(template: str, language: str) -> str:
    return template.format(language_name=LANGUAGE_NAMES[language], language_rule=LANGUAGE_RULES.get(language, ""))


def format_transcript(segments: list[Segment]) -> str:
    return "\n".join(f"[{s.id}] {s.speaker} ({_mmss(s.start)}): {s.text}" for s in segments)


def parse_minutes(text: str, language: str, valid_ids: set[int]) -> Minutes:
    """Parse the LLM's JSON reply. Raises ValueError if it is not valid minutes.

    Line ids that do not exist are removed, and an action item left pointing to no real
    transcript line is dropped: every action item must be traceable to what was said.
    """
    cleaned = re.sub(r"^\s*```(?:json)?\s*|\s*```\s*$", "", text.strip())
    data = json.loads(cleaned)
    if not isinstance(data, dict):
        raise ValueError("reply is not a JSON object")
    items = data.get("action_items") or []
    if not isinstance(items, list):
        raise ValueError("action_items is not a list")
    grounded = []
    for item in items:
        if isinstance(item, dict):
            ids = item.get("segment_ids") or []
            if not isinstance(ids, list):
                ids = [ids]
            item["segment_ids"] = [i for i in map(_as_id, ids) if i in valid_ids]
            if not item["segment_ids"]:
                continue
        grounded.append(item)
    data["action_items"] = grounded
    data["language"] = language
    return Minutes.model_validate(data)


def _as_id(value) -> int | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, str) and value.strip().isdigit():
        return int(value)
    return None


def split_segments(segments: list[Segment], max_chars: int = PIECE_CHARS) -> list[list[Segment]]:
    """Split a transcript into pieces on line boundaries, each at most max_chars when formatted.

    A single line longer than max_chars goes in a piece of its own.
    """
    pieces: list[list[Segment]] = []
    current: list[Segment] = []
    size = 0
    for seg in segments:
        line = len(format_transcript([seg])) + 1  # +1 for the newline that joins lines
        if current and size + line > max_chars + 1:
            pieces.append(current)
            current, size = [], 0
        current.append(seg)
        size += line
    if current:
        pieces.append(current)
    return pieces


def generate_minutes(segments: list[Segment], llm: ChatModel, language: str = "en") -> Minutes:
    valid_ids = {s.id for s in segments}
    pieces = split_segments(segments, PIECE_CHARS)
    if len(pieces) <= 1:
        system = _prompt(SYSTEM_PROMPT, language)
        return _ask(llm, system, format_transcript(segments), language, valid_ids)

    piece_system = _prompt(SYSTEM_PROMPT, "en")
    parts = [_ask(llm, piece_system, format_transcript(p), "en", {s.id for s in p}) for p in pieces]
    merge_system = _prompt(MERGE_PROMPT, language)
    return _ask(llm, merge_system, _merge_request(pieces, parts), language, valid_ids)


def _merge_request(pieces: list[list[Segment]], parts: list[Minutes]) -> str:
    blocks = []
    for k, (piece, part) in enumerate(zip(pieces, parts), start=1):
        span = f"{_mmss(piece[0].start)}-{_mmss(piece[-1].end)}"
        body = json.dumps(part.model_dump(exclude={"language"}), ensure_ascii=False)
        blocks.append(f"Part {k} of {len(parts)} ({span}):\n{body}")
    return "\n\n".join(blocks)


def _mmss(seconds: float) -> str:
    return f"{int(seconds) // 60:02d}:{int(seconds) % 60:02d}"


def _ask(llm: ChatModel, system: str, user: str, language: str, valid_ids: set[int]) -> Minutes:
    """One request, retried once if the reply is not valid minutes or is in the wrong script."""
    request = user
    problem = None
    for attempt in range(2):
        reply = llm.complete(system, request)
        try:
            minutes = parse_minutes(reply, language, valid_ids)
        except (ValueError, ValidationError):  # json.JSONDecodeError is a ValueError
            problem = "unreadable"
            continue
        fields = _written_fields(minutes)
        if language == "sa" and hindi_word_share(" ".join(fields)) > MAX_HINDI_SHARE:
            problem = "hindi"
            request = user + (
                "\n\nReminder: your last answer was in Hindi. Write every value in Sanskrit, not Hindi: "
                "Sanskrit verb forms, and no Hindi words such as है, में, की, का, के, को, से, किया, जाएगा."
            )
            continue
        if language in DEVANAGARI_LANGUAGES and not all(map(_mostly_devanagari, fields)):
            if attempt == 1 and _mostly_devanagari(minutes.summary):
                log.warning("minutes kept with some fields not in %s", LANGUAGE_NAMES[language])
                return minutes
            problem = "script"
            request = user + (
                f"\n\nReminder: write every summary, decision, task, deadline and question in "
                f"{LANGUAGE_NAMES[language]}, not English."
            )
            continue
        return minutes
    if problem == "hindi":
        raise LLMError("The model wrote Hindi instead of Sanskrit. Please try again.")
    if problem == "script":
        name = LANGUAGE_NAMES[language].split(" written")[0]
        raise LLMError(f"The model did not write the minutes in {name}. Please try again.")
    raise LLMError("The minutes could not be read from the model's reply. Please try again.")


DEVANAGARI_LANGUAGES = {"hi", "sa"}


def _written_fields(minutes: Minutes) -> list[str]:
    """Each text the model wrote, not counting owners (speaker labels and names stay as said)."""
    return [minutes.summary, *minutes.decisions, *minutes.open_questions, *(a.task for a in minutes.action_items)]


def _mostly_devanagari(text: str) -> bool:
    letters = [c for c in text if c.isalpha()]
    deva = sum(0x0900 <= ord(c) <= 0x097F for c in letters)
    return bool(letters) and deva / len(letters) >= 0.5
