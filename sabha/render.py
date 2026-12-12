"""Turn results into what the app displays."""

from .schema import Minutes, Segment

NONE = "None recorded."


def _mmss(seconds: float) -> str:
    return f"{int(seconds) // 60:02d}:{int(seconds) % 60:02d}"


def segments_table(segments: list[Segment]) -> list[list]:
    return [[_mmss(s.start), s.speaker, s.text] for s in segments]


def _bullets(items: list[str]) -> str:
    return "\n".join(f"- {i}" for i in items) if items else NONE


def minutes_markdown(minutes: Minutes) -> str:
    actions = (
        "\n".join(
            f"- {a.task} (owner: {a.owner or 'not stated'}; deadline: {a.deadline or 'not stated'})"
            for a in minutes.action_items
        )
        or NONE
    )
    return (
        f"## Summary\n{minutes.summary}\n\n"
        f"## Decisions\n{_bullets(minutes.decisions)}\n\n"
        f"## Action items\n{actions}\n\n"
        f"## Open questions\n{_bullets(minutes.open_questions)}\n"
    )
