"""Load a recording, convert it to 16 kHz mono, and reject files we cannot use."""

from dataclasses import dataclass
from math import gcd
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

TARGET_RATE = 16000
SUPPORTED = {".wav", ".mp3", ".m4a", ".ogg", ".flac", ".webm"}
NEEDS_PYAV = {".m4a", ".webm"}  # formats libsndfile cannot read
SILENCE_RMS = 1e-3


class AudioError(Exception):
    """A recording that cannot be processed; the message is shown to the user."""


@dataclass
class Audio:
    samples: np.ndarray  # float32, mono
    sample_rate: int = TARGET_RATE

    @property
    def duration(self) -> float:
        return len(self.samples) / self.sample_rate


def load_audio(path: str | Path, max_seconds: float = 1800) -> Audio:
    path = Path(path)
    ext = path.suffix.lower()
    if ext not in SUPPORTED:
        raise AudioError(f"Unsupported file type '{ext}'. Use one of: {', '.join(sorted(SUPPORTED))}.")

    samples, rate = _decode_with_pyav(path) if ext in NEEDS_PYAV else _decode_with_soundfile(path, max_seconds)
    if samples.size == 0:
        raise AudioError("The recording is empty.")

    if rate != TARGET_RATE:
        g = gcd(rate, TARGET_RATE)
        samples = resample_poly(samples, TARGET_RATE // g, rate // g).astype(np.float32)
    audio = Audio(samples=samples.astype(np.float32, copy=False))

    if audio.duration > max_seconds:
        raise _too_long(audio.duration, max_seconds)
    if float(np.sqrt(np.mean(audio.samples**2))) < SILENCE_RMS:
        raise AudioError("No speech found: the recording is silent or almost silent.")
    return audio


def _too_long(duration: float, max_seconds: float) -> AudioError:
    return AudioError(
        f"The recording is {duration / 60:.1f} minutes long, longer than the {max_seconds / 60:.0f}-minute limit."
    )


def _decode_with_soundfile(path: Path, max_seconds: float) -> tuple[np.ndarray, int]:
    try:
        info = sf.info(path)
    except Exception as exc:
        raise AudioError(f"Could not read '{path.name}': it is empty or not a valid audio file.") from exc
    if info.duration > max_seconds:
        raise _too_long(info.duration, max_seconds)
    try:
        data, rate = sf.read(path, dtype="float32", always_2d=True)
    except Exception as exc:  # libsndfile raises several types for bad input
        raise AudioError(f"Could not read '{path.name}': it is empty or not a valid audio file.") from exc
    return data.mean(axis=1), rate


def _decode_with_pyav(path: Path) -> tuple[np.ndarray, int]:
    try:
        import av
    except ImportError as exc:
        raise AudioError(f"'{path.suffix}' files need PyAV, which is not available here. Convert to WAV or MP3.") from exc
    try:
        with av.open(str(path)) as container:
            resampler = av.AudioResampler(format="flt", layout="mono", rate=TARGET_RATE)
            parts = [
                frame.to_ndarray().reshape(-1)
                for packet_frame in container.decode(audio=0)
                for frame in resampler.resample(packet_frame)
            ]
    except Exception as exc:
        raise AudioError(f"Could not read '{path.name}': it is empty or not a valid audio file.") from exc
    samples = np.concatenate(parts) if parts else np.zeros(0, dtype=np.float32)
    return samples, TARGET_RATE
