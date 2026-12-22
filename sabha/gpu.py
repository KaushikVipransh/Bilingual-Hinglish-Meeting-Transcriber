"""Run transcription on Hugging Face ZeroGPU when the app is deployed there; unchanged elsewhere.

ZeroGPU lends a GPU only while a function decorated with `spaces.GPU` runs, and charges the
visitor's daily quota (5 minutes for a free account) for the time asked for. So only
transcription runs there, and it asks for time in proportion to the recording's length.
"""

from typing import Callable

from .audio import Audio

BASE_GPU_SECONDS = 20
GPU_SECONDS_PER_AUDIO_SECOND = 0.1  # estimate; to be measured on the Space
MAX_GPU_SECONDS = 240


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
        self._run = gpu(duration=gpu_seconds)(inner.transcribe) if gpu else inner.transcribe

    def transcribe(self, audio: Audio):
        return self._run(audio)
