"""Run every step in order: audio → transcript → minutes."""

from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from .asr import Transcriber
from .audio import AudioError, load_audio
from .minutes import ChatModel, generate_minutes
from .schema import Minutes, Segment

Progress = Callable[[float, str], None]


@dataclass
class MeetingResult:
    segments: list[Segment]
    minutes: Minutes


def run(
    path: str | Path,
    transcriber: Transcriber,
    llm: ChatModel,
    language: str = "en",
    progress: Progress | None = None,
) -> MeetingResult:
    report = progress or (lambda frac, msg: None)
    report(0.0, "Reading the recording")
    audio = load_audio(path)
    report(0.1, "Transcribing")
    segments = transcriber.transcribe(audio)
    if not segments:
        raise AudioError("No speech found: no words could be recognised in the recording.")
    report(0.7, "Writing the minutes")
    minutes = generate_minutes(segments, llm, language=language)
    report(1.0, "Done")
    return MeetingResult(segments=segments, minutes=minutes)
