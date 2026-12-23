"""Turn results into what the app displays."""

from .schema import LANGUAGE_NAMES, Minutes, Segment

NONE = "None recorded."


def _mmss(seconds: float) -> str:
    return f"{int(seconds) // 60:02d}:{int(seconds) % 60:02d}"


def segments_table(segments: list[Segment]) -> list[list]:
    return [[_mmss(s.start), s.speaker, s.text] for s in segments]


def _bullets(items: list[str]) -> str:
    return "\n".join(f"- {i}" for i in items) if items else NONE


def minutes_markdown(minutes: Minutes, segments: list[Segment] | None = None) -> str:
    starts = {s.id: s.start for s in segments or []}

    def action(a) -> str:
        line = f"- {a.task} (owner: {a.owner or 'not stated'}; deadline: {a.deadline or 'not stated'}"
        said = sorted({_mmss(starts[i]) for i in a.segment_ids if i in starts})
        if said:
            line += "; said at " + ", ".join(said)
        return line + ")"

    actions = "\n".join(action(a) for a in minutes.action_items) or NONE
    language = LANGUAGE_NAMES[minutes.language].split(" written")[0]
    return (
        f"_Minutes language: {language}_\n\n"
        f"## Summary\n{minutes.summary}\n\n"
        f"## Decisions\n{_bullets(minutes.decisions)}\n\n"
        f"## Action items\n{actions}\n\n"
        f"## Open questions\n{_bullets(minutes.open_questions)}\n"
    )
