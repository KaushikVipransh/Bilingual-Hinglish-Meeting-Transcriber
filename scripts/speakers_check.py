"""Check speaker labels and word times on a clip whose speakers are known (Phase 4).

Run on a Linux GPU machine after `pip install pyannote.audio==4.2.0` (notebook 09 does this),
in a fresh Python process, so that packages the install updated are loaded only in their new versions.
"""

import json, sys, time
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
INPUT, OUT = Path("/kaggle/input"), Path("/kaggle/working")

import numpy as np, torch, transformers, pyannote.audio
print("torch", torch.__version__, "| numpy", np.__version__, "| transformers", transformers.__version__,
      "| pyannote", pyannote.audio.__version__, "|", torch.cuda.get_device_name(0), flush=True)
MODEL = next(p.parent for p in INPUT.glob("**/config.yaml") if (p.parent / "segmentation").exists())
AUDIO = next(INPUT.glob("**/mucs/train/transcripts")).parent.parent
validation = [json.loads(l) for l in open(next(INPUT.glob("**/mucs_corrected/validation.jsonl")), encoding="utf-8")]
by_recording = defaultdict(list)
for r in validation: by_recording[r["audio_path"]].append(r)
print("pyannote model:", MODEL, sorted(p.name for p in MODEL.iterdir()), flush=True)


from sabha.audio import Audio, load_audio

recordings = sorted(by_recording, key=lambda p: -sum(r["duration"] for r in by_recording[p]))
a, b = (load_audio(AUDIO / p).samples for p in recordings[:2])
def part(x, start, seconds): return x[int(start * 16000): int((start + seconds) * 16000)]
clip = Audio(np.concatenate([part(a, 30, 60), part(b, 30, 60), part(a, 120, 30)]))
truth = [(0, 60, "A"), (60, 120, "B"), (120, 150, "A")]
print("recordings", recordings[:2], "| clip", clip.duration, "s")

from sabha.diarize import PyannoteDiarizer

diarizer = PyannoteDiarizer(str(MODEL), device="cuda"); diarizer.load()
diarizer.diarize(Audio(clip.samples[:16000 * 5]))  # warm up
start = time.time(); turns = diarizer.diarize(clip); diarize_seconds = time.time() - start
print(f"diarized {clip.duration:.0f} s in {diarize_seconds:.1f} s")
for t in turns: print(f"  {t.start:6.1f} {t.end:6.1f} {t.speaker}")

def agreement(turns, truth):
    """Share of seconds where the best one-to-one speaker mapping agrees with the truth."""
    from itertools import permutations
    seconds = np.arange(0, 150, 0.1)
    said = [next((t.speaker for t in turns if t.start <= s < t.end), None) for s in seconds]
    real = [next(w for a_, b_, w in truth if a_ <= s < b_) for s in seconds]
    names = sorted({x for x in said if x})
    best = 0
    for perm in permutations(names, min(2, len(names))):
        mapping = dict(zip(perm, "AB"))
        best = max(best, np.mean([mapping.get(x) == y for x, y in zip(said, real)]))
    return float(best)
print("speakers found:", len({t.speaker for t in turns}), "| agreement with the truth:", round(agreement(turns, truth), 3))

from sabha.asr import DEFAULT_MODEL, SAFEGUARDS
from transformers import pipeline

asr = pipeline("automatic-speech-recognition", model=DEFAULT_MODEL, device="cuda", dtype=torch.float16)
kwargs = {"task": "transcribe", "language": "hi", **SAFEGUARDS}
results = {}
for mode in (True, "word"):
    start = time.time()
    r = asr({"raw": clip.samples, "sampling_rate": 16000}, return_timestamps=mode, generate_kwargs=kwargs)
    results[str(mode)] = {"seconds": time.time() - start, "chunks": r["chunks"]}
    print(f"timestamps={mode}: {len(r['chunks'])} chunks in {time.time() - start:.1f} s")
words = results["word"]["chunks"]
print("words without an end time:", sum(c["timestamp"][1] is None for c in words))
print("segments:", [(c["timestamp"], c["text"][:50]) for c in results["True"]["chunks"]])
for edge in (60, 120):
    near = [c for c in words if c["timestamp"][0] is not None and abs(c["timestamp"][0] - edge) < 3]
    print(f"words near the speaker change at {edge} s:", [(round(c["timestamp"][0], 2), c["text"]) for c in near])

from sabha.diarize import Word, assign_speakers
from sabha.schema import Segment

segments = [Segment(id=i, start=c["timestamp"][0], end=c["timestamp"][1] or c["timestamp"][0], text=c["text"].strip())
            for i, c in enumerate(results["True"]["chunks"])]
word_list = [Word(c["timestamp"][0], c["timestamp"][1] or c["timestamp"][0], c["text"].strip()) for c in words]
per_segment = [[w for w in word_list if s.start <= (w.start + w.end) / 2 < max(s.end, s.start + 0.01)] for s in segments]
labelled = assign_speakers(segments, turns, per_segment)
for s in labelled: print(f"{s.start:6.1f} {s.end:6.1f} {s.speaker} {s.text[:70]}")

ten_minutes = Audio(load_audio(AUDIO / recordings[0]).samples[:16000 * 600])
start = time.time(); diarizer.diarize(ten_minutes); ten = time.time() - start
print(f"diarization of {ten_minutes.duration:.0f} s: {ten:.1f} s")
json.dump({"turns": [t.__dict__ for t in turns], "agreement": agreement(turns, truth), "diarize_150s": diarize_seconds,
           "diarize_600s": ten, "asr": {k: {"seconds": v["seconds"], "chunks": len(v["chunks"])} for k, v in results.items()},
           "labelled": [s.model_dump() for s in labelled]}, open(OUT / "check.json", "w"), indent=1, ensure_ascii=False)
