"""Transcribe a test manifest with a speech model and score the result.

Hypotheses are saved as JSON lines while the run goes on, so a run that is cut off can be
continued, and scores can be recomputed later without a GPU.
"""

import json
from pathlib import Path
from typing import Callable, Sequence

import numpy as np
import soundfile as sf

from evaluation.metrics import Mapping, bootstrap_ci, cer, t_wer, wer
from sabha.asr import SAFEGUARDS

RATE = 16000
MAX_SAMPLES = 30 * RATE  # Whisper's input window

TranscribeBatch = Callable[[list[np.ndarray]], list[str]]


def read_hypotheses(path: str | Path) -> dict[str, str]:
    """Read saved hypotheses. Only the last line may be damaged (the run was cut off there)."""
    path = Path(path)
    if not path.exists():
        return {}
    lines = [line for line in path.read_text(encoding="utf-8").split("\n") if line.strip()]
    done = {}
    for i, line in enumerate(lines):
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            if i == len(lines) - 1:
                break
            raise
        done[row["id"]] = row["text"]
    return done


def _write(file, utterance_id: str, text: str) -> None:
    file.write(json.dumps({"id": utterance_id, "text": text}, ensure_ascii=False) + "\n")


def transcribe_manifest(
    rows: Sequence[dict],
    data_dir: str | Path,
    transcribe: TranscribeBatch,
    out: str | Path,
    batch_size: int = 16,
    progress: Callable[[int, int], None] | None = None,
) -> None:
    """Transcribe every row not already in `out`. Clips over 30 s are split and their text joined."""
    done = read_hypotheses(out)
    # Longest first: clips of similar length share a batch, and running out of memory shows at once.
    todo = sorted((r for r in rows if r["id"] not in done), key=lambda r: -r["duration"])
    with open(out, "w", encoding="utf-8") as f:
        for utterance_id, text in done.items():  # drops a half-written last line
            _write(f, utterance_id, text)
        f.flush()
        for first in range(0, len(todo), batch_size):
            batch, pieces, counts = todo[first : first + batch_size], [], []
            for r in batch:
                clip, rate = sf.read(
                    Path(data_dir) / r["audio_path"],
                    start=round(r["start"] * RATE),
                    stop=round(r["end"] * RATE),
                    dtype="float32",
                )
                if rate != RATE:
                    raise ValueError(f"{r['audio_path']} is {rate} Hz, expected {RATE}")
                parts = [clip[i : i + MAX_SAMPLES] for i in range(0, len(clip), MAX_SAMPLES)]
                pieces += parts
                counts.append(len(parts))
            texts = iter(transcribe(pieces))
            for r, n in zip(batch, counts):
                _write(f, r["id"], " ".join(next(texts).strip() for _ in range(n)))
            f.flush()
            if progress:
                progress(min(first + batch_size, len(todo)), len(todo))


def score(rows: Sequence[dict], hypotheses: dict[str, str], mapping: Mapping) -> dict:
    """WER, CER and T-WER with 95% confidence intervals over recordings."""
    found = sum(r["id"] in hypotheses for r in rows)
    if found < len(rows):
        raise ValueError(f"only {found} of {len(rows)} utterances are transcribed")
    refs = [r["text"] for r in rows]
    hyps = [hypotheses[r["id"]] for r in rows]
    recordings = [r["audio_path"] for r in rows]
    result: dict = {"utterances": len(rows), "recordings": len(set(recordings))}
    for name, metric in {
        "wer": wer,
        "cer": cer,
        "t_wer": lambda a, b: t_wer(a, b, mapping),
    }.items():
        total = metric(refs, hyps)
        result[name] = {
            "rate": total.rate,
            "errors": total.errors,
            "reference_length": total.reference_length,
            "ci95": list(bootstrap_ci(refs, hyps, recordings, metric)),
        }
    return result


def to_text(processor, tokens) -> list[str]:
    """Token ids to text. A clip with no speech makes transformers return the whole batch as floats."""
    return processor.batch_decode(tokens.long(), skip_special_tokens=True)


def whisper(
    model_path: str,
    generation_config: str | None = None,
    language: str = "hi",
    timestamps: bool = True,
    safeguards: bool = True,
) -> TranscribeBatch:
    """Whisper with the same safeguards as the app, the same for every model.

    Plain greedy decoding lets ready-made Whisper repeat one word until it runs out of room,
    which would make the baseline look far worse than it is in use. A looping or low-confidence
    clip is decoded again at a higher temperature; the random seed is fixed for each batch.

    `generation_config` names a model to borrow settings from, for checkpoints too old to have them.
    Set `timestamps=False` for models that were fine-tuned on text without timestamps,
    and `safeguards=False` for plain greedy decoding.
    """
    import torch
    from transformers import GenerationConfig, WhisperForConditionalGeneration, WhisperProcessor

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32
    processor = WhisperProcessor.from_pretrained(generation_config or model_path)
    model = WhisperForConditionalGeneration.from_pretrained(model_path, dtype=dtype).to(device).eval()
    if generation_config:
        model.generation_config = GenerationConfig.from_pretrained(generation_config)

    def transcribe(clips: list[np.ndarray]) -> list[str]:
        inputs = processor.feature_extractor(clips, sampling_rate=RATE, return_tensors="pt", return_attention_mask=True)
        torch.manual_seed(13)
        with torch.inference_mode():
            tokens = model.generate(
                inputs.input_features.to(device, dtype),
                attention_mask=inputs.attention_mask.to(device),
                language=language,
                task="transcribe",
                return_timestamps=timestamps,
                **(SAFEGUARDS if safeguards else {"do_sample": False}),
            )
        return to_text(processor, tokens)

    return transcribe
