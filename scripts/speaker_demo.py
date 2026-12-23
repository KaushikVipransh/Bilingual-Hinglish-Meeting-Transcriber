"""The app's speaker path on 5 minutes of one AMI meeting, timed in parts (Phase 4).

Run on a Linux GPU machine after `pip install pyannote.audio==4.2.0` (notebook 11 does this),
in a fresh Python process, so that packages the install updated are loaded only in their new versions.
"""

import io
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
INPUT, OUT = Path("/kaggle/input"), Path("/kaggle/working")
MEETING, SECONDS = "IS1009a", 300

import numpy as np
import pyarrow.parquet as pq
import soundfile as sf
import torch
from huggingface_hub import hf_hub_download, list_repo_files

from sabha.asr import from_env
from sabha.audio import Audio
from sabha.diarize import PyannoteDiarizer, SpeakerTranscriber, clips_from_turns

print("torch", torch.__version__, "|", torch.cuda.get_device_name(0), flush=True)
samples = None
for name in sorted(f for f in list_repo_files("diarizers-community/ami", repo_type="dataset") if f.startswith("ihm/test-")):
    for audio in pq.read_table(hf_hub_download("diarizers-community/ami", name, repo_type="dataset"), columns=["audio"]).column("audio").to_pylist():
        if MEETING in (audio.get("path") or ""):
            samples, rate = sf.read(io.BytesIO(audio["bytes"]), dtype="float32")
            break
    if samples is not None:
        break
assert rate == 16000
demo = Audio(np.ascontiguousarray(samples[: rate * SECONDS]))

MODEL = next(p.parent for p in INPUT.glob("**/config.yaml") if (p.parent / "segmentation").exists())
diarizer = PyannoteDiarizer(str(MODEL), device="cuda"); diarizer.load()
asr = from_env({}); asr.device = "cuda"; asr.load()
asr.transcribe_clips([demo.samples[:16000]]); diarizer.diarize(Audio(demo.samples[: 16000 * 5]))  # warm up

start = time.time(); turns = diarizer.diarize(demo); diarize_s = time.time() - start
clips = clips_from_turns(turns)
start = time.time(); texts = asr.transcribe_clips([demo.samples[int(c.start * 16000): int(c.end * 16000)] for c in clips]); asr_s = time.time() - start
start = time.time(); segments = SpeakerTranscriber(diarizer, asr).transcribe(demo); total_s = time.time() - start
print(f"{MEETING}, first {SECONDS} s: {len(turns)} turns -> {len(clips)} clips, {len(segments)} segments, "
      f"{len({s.speaker for s in segments})} speakers")
print(f"diarize {diarize_s:.1f} s, transcribe clips {asr_s:.1f} s, whole path {total_s:.1f} s "
      f"({total_s / SECONDS:.3f} s per second of audio)")
for s in segments:
    print(f"  {s.start:6.1f} {s.end:6.1f} {s.speaker}  {s.text[:110]}")
json.dump({"meeting": MEETING, "seconds": SECONDS, "diarize_s": diarize_s, "asr_s": asr_s, "total_s": total_s,
           "clips": len(clips), "segments": [s.model_dump() for s in segments]},
          open(OUT / "speaker_demo.json", "w"), indent=1, ensure_ascii=False)
