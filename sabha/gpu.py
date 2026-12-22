"""Run transcription on Hugging Face ZeroGPU when the app is deployed there; unchanged elsewhere.

ZeroGPU lends a GPU only while a function decorated with `spaces.GPU` runs, and charges the
visitor's daily quota (5 minutes for a free account) for the time asked for. So only
transcription runs there, and it asks for time in proportion to the recording's length.
"""

import logging
import time
from typing import Callable

from .audio import Audio

log = logging.getLogger(__name__)

BASE_GPU_SECONDS = 20
# Measured on the Space (23 Dec 2026): 10 minutes of Hinglish took 78.4 s, about 0.13 s per second.
# ZeroGPU stops a function that runs past the time it asked for, so ask for some more.
GPU_SECONDS_PER_AUDIO_SECOND = 0.15
MAX_GPU_SECONDS = 300  # a free account's whole daily quota


def gpu_seconds(audio: Audio) -> int:
    return int(min(MAX_GPU_SECONDS, BASE_GPU_SECONDS + GPU_SECONDS_PER_AUDIO_SECOND * audio.duration))


def zero_gpu() -> Callable | None:
    """`spaces.GPU` on a ZeroGPU Space, None elsewhere (the package exists only there)."""
    try:
        import spaces
    except ImportError:
        return None
    return spaces.GPU


class GPUTranscriber:
    def __init__(self, inner, gpu: Callable | None = None):
        def timed(audio: Audio):
            start = time.monotonic()
            segments = inner.transcribe(audio)
            log.info("transcribed %.0f s of audio in %.1f s on the GPU, asked for %d s",
                     audio.duration, time.monotonic() - start, gpu_seconds(audio))
            return segments

        self._run = gpu(duration=gpu_seconds)(timed) if gpu else timed

    def transcribe(self, audio: Audio):
        return self._run(audio)
