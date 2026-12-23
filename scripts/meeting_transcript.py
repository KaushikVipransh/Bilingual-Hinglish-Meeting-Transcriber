"""The app's speaker path on one whole recording from a Kaggle input, timed in parts (Phase 4 checks).

Reads the first .flac or .wav under /kaggle/input (16 kHz mono), finds speaker turns with
pyannote community-1 and transcribes each turn with the fine-tuned Whisper, as the Space does.
Run in a fresh Python process after `pip install pyannote.audio==4.2.0` (notebook 12 does this).
"""

import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
INPUT, OUT = Path("/kaggle/input"), Path("/kaggle/working")

import soundfile as sf
import torch

from sabha.asr import from_env
from sabha.audio import Audio
from sabha.diarize import PyannoteDiarizer, SpeakerTranscriber

print("torch", torch.__version__, "|", torch.cuda.get_device_name(0), flush=True)
path = next(p for p in sorted(INPUT.glob("**/*")) if p.suffix in (".flac", ".wav"))
samples, rate = sf.read(path, dtype="float32")
assert rate == 16000 and samples.ndim == 1, (rate, samples.shape)
audio = Audio(samples)

MODEL = next(p.parent for p in INPUT.glob("**/config.yaml") if (p.parent / "segmentation").exists())
diarizer = PyannoteDiarizer(str(MODEL), device="cuda"); diarizer.load()
asr = from_env({}); asr.device = "cuda"; asr.load()
asr.transcribe_clips([samples[:16000]]); diarizer.diarize(Audio(samples[: 16000 * 5]))  # warm up


class Timed:
    """Wraps the diarizer or the speech model and adds up the time spent in it."""

    def __init__(self, inner, method):
        self.inner, self.method, self.seconds = inner, method, 0.0

    def __getattr__(self, name):
        if name != self.method:
            return getattr(self.inner, name)

        def call(*args, **kw):
            start = time.time()
            try:
                return getattr(self.inner, name)(*args, **kw)
            finally:
                self.seconds += time.time() - start
        return call


d, a = Timed(diarizer, "diarize"), Timed(asr, "transcribe_clips")
start = time.time(); segments = SpeakerTranscriber(d, a).transcribe(audio); total_s = time.time() - start
print(f"{path.name}: {audio.duration:.0f} s, {len(segments)} segments, {len({s.speaker for s in segments})} speakers")
print(f"diarize {d.seconds:.1f} s, transcribe {a.seconds:.1f} s, whole path {total_s:.1f} s "
      f"({total_s / audio.duration:.3f} s per second of audio)")
for s in segments[:40]:
    print(f"  {s.start:7.1f} {s.end:7.1f} {s.speaker}  {s.text[:110]}")
json.dump({"file": path.name, "seconds": audio.duration, "diarize_s": d.seconds, "asr_s": a.seconds, "total_s": total_s,
           "gpu": torch.cuda.get_device_name(0), "segments": [s.model_dump() for s in segments]},
          open(OUT / "meeting_transcript.json", "w"), indent=1, ensure_ascii=False)
