"""Speaker diarization error (DER) of pyannote community-1 on the 16 AMI test meetings (RQ2).

Run on a Linux GPU machine after `pip install pyannote.audio==4.2.0 pyannote.metrics` (notebook 10 does this),
in a fresh Python process, so that packages the install updated are loaded only in their new versions.
"""

import json, sys, time, urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
INPUT, OUT, DATA = Path("/kaggle/input"), Path("/kaggle/working"), Path("/kaggle/tmp/ami")
DATA.mkdir(parents=True, exist_ok=True)
import numpy as np, torch, pyannote.audio
from pyannote.database.util import load_rttm, load_uem
from pyannote.metrics.diarization import DiarizationErrorRate
print("torch", torch.__version__, "| pyannote", pyannote.audio.__version__, "|", torch.cuda.get_device_name(0))
MODEL = next(p.parent for p in INPUT.glob("**/config.yaml") if (p.parent / "segmentation").exists())

SETUP = "https://raw.githubusercontent.com/pyannote/AMI-diarization-setup/main"
def fetch(url, path, tries=5):
    for i in range(tries):
        try:
            if not path.exists(): urllib.request.urlretrieve(url, path)
            return path
        except Exception as e:
            print("retry", url, e); time.sleep(30 * (i + 1))
    raise RuntimeError(url)
meetings = fetch(f"{SETUP}/lists/test.meetings.txt", DATA / "test.meetings.txt").read_text().split()
for m in meetings:
    fetch(f"{SETUP}/only_words/rttms/test/{m}.rttm", DATA / f"{m}.rttm")
    fetch(f"{SETUP}/uems/test/{m}.uem", DATA / f"{m}.uem")

# Audio: the Edinburgh server often answers 503, so take the same Mix-Headset recordings from the
# Hugging Face copy (diarizers-community/ami, "ihm", CC BY 4.0) and name them from their file names.
import pyarrow.parquet as pq
import soundfile as sf
from huggingface_hub import hf_hub_download, list_repo_files

for name in sorted(f for f in list_repo_files("diarizers-community/ami", repo_type="dataset") if f.startswith("ihm/test-")):
    table = pq.read_table(hf_hub_download("diarizers-community/ami", name, repo_type="dataset"), columns=["audio"])
    for audio in table.column("audio").to_pylist():
        meeting = next((m for m in meetings if m in (audio.get("path") or "")), None)
        print(name, audio.get("path"), "->", meeting, flush=True)
        if meeting:
            (DATA / f"{meeting}.wav").write_bytes(audio["bytes"])
missing = [m for m in meetings if not (DATA / f"{m}.wav").exists()]
assert not missing, f"no audio for {missing}"
for m in meetings:  # the audio must cover the official scoring region
    uem_end = float((DATA / f"{m}.uem").read_text().split()[3])
    seconds = sf.info(DATA / f"{m}.wav").duration
    assert abs(seconds - uem_end) < 5 or seconds > uem_end, (m, seconds, uem_end)
print(len(meetings), "meetings:", meetings)

from sabha.audio import load_audio
from sabha.diarize import PyannoteDiarizer

diarizer = PyannoteDiarizer(str(MODEL), device="cuda"); diarizer.load()
pipeline = diarizer._pipeline
rows, hours, seconds = [], 0.0, 0.0
for m in meetings:
    audio = load_audio(DATA / f"{m}.wav", max_seconds=4 * 3600)
    start = time.time()
    out = pipeline({"waveform": torch.from_numpy(audio.samples)[None], "sample_rate": audio.sample_rate})
    seconds += time.time() - start; hours += audio.duration / 3600
    reference, uem = load_rttm(DATA / f"{m}.rttm")[m], load_uem(DATA / f"{m}.uem")[m]
    row = {"meeting": m, "hours": audio.duration / 3600}
    for name, hyp in (("full", out.speaker_diarization), ("exclusive", out.exclusive_speaker_diarization)):
        metric = DiarizationErrorRate(collar=0.0, skip_overlap=False)
        c = metric(reference, hyp, uem=uem, detailed=True)
        row[name] = {k: c[k] for k in ("total", "missed detection", "false alarm", "confusion")}
        row[name]["speakers_found"] = len(hyp.labels())
    row["speakers_true"] = len(reference.labels())
    rows.append(row)
    print(m, {n: round(100 * (r["missed detection"] + r["false alarm"] + r["confusion"]) / r["total"], 1) for n, r in ((n, row[n]) for n in ("full", "exclusive"))},
          "speakers", row["speakers_true"], "found", row["full"]["speakers_found"], flush=True)

def der(rows, name):
    t = {k: sum(r[name][k] for r in rows) for k in ("total", "missed detection", "false alarm", "confusion")}
    return {"der": (t["missed detection"] + t["false alarm"] + t["confusion"]) / t["total"],
            **{k: t[k] / t["total"] for k in ("missed detection", "false alarm", "confusion")}}

rng = np.random.default_rng(13)
summary = {"meetings": len(rows), "hours": hours, "gpu_seconds": seconds, "gpu_seconds_per_audio_hour": seconds / hours}
for name in ("full", "exclusive"):
    boot = sorted(der([rows[i] for i in rng.integers(0, len(rows), len(rows))], name)["der"] for _ in range(2000))
    summary[name] = der(rows, name) | {"ci95": [boot[49], boot[1949]]}
    s = summary[name]
    print(f"{name:9} DER {100*s['der']:.1f}% [{100*s['ci95'][0]:.1f}, {100*s['ci95'][1]:.1f}]  missed {100*s['missed detection']:.1f}  "
          f"false alarm {100*s['false alarm']:.1f}  confusion {100*s['confusion']:.1f}")
print(f"{hours:.2f} h of audio in {seconds/60:.1f} GPU minutes ({seconds/hours:.0f} s per hour)")
json.dump({"summary": summary, "meetings": rows}, open(OUT / "der_ami.json", "w"), indent=1)


# The app's path on real meeting audio: speaker turns first, then each turn transcribed as a clip.
from sabha.asr import from_env
from sabha.audio import Audio
from sabha.diarize import SpeakerTranscriber

asr = from_env({}); asr.device = "cuda"; asr.load()
demo = Audio(load_audio(DATA / f"{meetings[0]}.wav", max_seconds=4 * 3600).samples[: 16000 * 300])
start = time.time(); segments = SpeakerTranscriber(diarizer, asr).transcribe(demo); took = time.time() - start
print(f"\n{meetings[0]}, first {demo.duration:.0f} s: {len(segments)} segments, {len({s.speaker for s in segments})} speakers, "
      f"{took:.1f} s on the GPU ({took / demo.duration:.3f} s per second of audio)")
for s in segments[:25]:
    print(f"  {s.start:6.1f} {s.end:6.1f} {s.speaker}  {s.text[:100]}")
json.dump({"meeting": meetings[0], "seconds": demo.duration, "gpu_seconds": took, "segments": [s.model_dump() for s in segments]},
          open(OUT / "demo_transcript.json", "w"), indent=1, ensure_ascii=False)
