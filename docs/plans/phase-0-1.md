# Phases 0–1: Setup and Basic Working Version

> Executed inline (superpowers:executing-plans). Steps use checkbox syntax.

**Goal:** One audio file goes in; a transcript and structured minutes come out, through a local Gradio page.

**Architecture:** A `sabha` Python package of small modules joined by `pipeline.run`. Heavy parts (Whisper, Groq) sit behind small interfaces, so tests use fakes and CI needs no model downloads or API keys.

**Tech stack:** Python 3.12, pydantic v2, PyAV (decodes audio without a system ffmpeg), transformers + torch, httpx, Gradio, pytest.

**Spec:** [Implementation_Plan.md](../Implementation_Plan.md), Phases 0 and 1.

## Global constraints

- Audio is converted to 16 kHz mono float32. Accepted: `.wav .mp3 .m4a .ogg .flac .webm`. Maximum length: 30 minutes.
- LLM: Groq, OpenAI-compatible endpoint `https://api.groq.com/openai/v1/chat/completions`, default model `openai/gpt-oss-120b`, key from env `GROQ_API_KEY`.
- Minutes languages: `en` English, `hinglish` Roman Hinglish, `hi` Devanagari Hindi, `sa` Sanskrit.
- No secrets, audio or model files in git. `.env` is ignored.
- Tests marked `slow` (real model download) are skipped unless `--runslow` is given; CI runs the fast suite only.

## Review focus

1. Silent or near-silent audio → `AudioError("No speech found …")`, never invented text (Task 2).
2. Meeting with no decisions or tasks → empty lists, not made-up items (Task 4: parser accepts empty lists; prompt says so).
3. Groq 429 rate limit → retried using `retry-after`, then a clear `LLMError` (Task 4).
4. LLM returns broken JSON → one retry, then `LLMError` (Task 5).
5. Action item cites a segment id that does not exist → that id is dropped (Task 5).

---

### Task 1: Project skeleton and shared types

**Files:** Create `pyproject.toml`, `sabha/__init__.py`, `sabha/schema.py`, `tests/conftest.py`, `tests/test_schema.py`, `.github/workflows/tests.yml`; modify `.gitignore`.

**Interfaces — Produces:**
- `Segment(id: int, start: float, end: float, speaker: str = "SPEAKER_00", text: str)`; `end >= start` enforced.
- `ActionItem(task: str, owner: str | None = None, deadline: str | None = None, segment_ids: list[int] = [])`
- `Minutes(language: Literal["en","hinglish","hi","sa"], summary: str, decisions: list[str] = [], action_items: list[ActionItem] = [], open_questions: list[str] = [])`

- [ ] Write `tests/test_schema.py`: valid Segment; Segment with `end < start` raises `ValidationError`; ActionItem owner/deadline default to `None`; Minutes rejects language `"fr"`.
- [ ] Run `pytest tests/test_schema.py` → FAIL (module missing).
- [ ] Implement `sabha/schema.py`.
- [ ] Run → PASS. Commit.

### Task 2: Audio loading and validation

**Files:** Create `sabha/audio.py`, `tests/test_audio.py`.

**Interfaces — Produces:** `AudioError(Exception)`; `Audio(samples: np.ndarray, sample_rate: int = 16000)` with property `duration: float`; `load_audio(path: str | Path, max_seconds: float = 1800) -> Audio`.

- [ ] Tests (files generated in `tmp_path`): 44.1 kHz stereo WAV tone → 16 kHz mono, duration within 0.05 s; MP3 decodes; `.txt` → `AudioError` mentioning "Unsupported"; corrupt `.wav` → `AudioError` "Could not read"; zero-length → `AudioError`; all-zero samples → `AudioError` "No speech found"; length over `max_seconds` → `AudioError` "longer than".
- [ ] Run → FAIL. Implement with PyAV decode + resample to `s16`/mono/16 kHz; silence = RMS < 1e-3. Run → PASS. Commit.

### Task 3: Speech recognition

**Files:** Create `sabha/asr.py`, `tests/test_asr.py`.

**Interfaces — Consumes:** `Audio`, `Segment`. **Produces:** `Transcriber` protocol `transcribe(audio: Audio) -> list[Segment]`; `chunks_to_segments(chunks: list[dict]) -> list[Segment]`; `WhisperTranscriber(model_id: str = "openai/whisper-small", device: str | None = None, language: str | None = None)`.

- [ ] Tests for `chunks_to_segments`: maps HF pipeline chunks `{"text", "timestamp": (s, e)}` to Segments with ids 0..n-1 and stripped text; drops empty-text chunks; a `None` end time becomes the start time of the next chunk, or start + 1 s for the last one.
- [ ] Slow test (`@pytest.mark.slow`): real `whisper-small` transcribes `tests/fixtures/hello.wav` (SAPI-generated English) and the text contains "meeting".
- [ ] Run → FAIL. Implement: model loaded lazily on first call; HF `pipeline("automatic-speech-recognition", chunk_length_s=30, return_timestamps=True)`. Run → PASS. Commit.

### Task 4: Groq client

**Files:** Create `sabha/llm.py`, `tests/test_llm.py`.

**Interfaces — Produces:** `LLMError(Exception)`; `GroqClient(api_key: str | None = None, model: str = "openai/gpt-oss-120b", max_retries: int = 3, transport: httpx.BaseTransport | None = None, sleep: Callable[[float], None] = time.sleep)`; `GroqClient.complete(system: str, user: str, json_mode: bool = True) -> str`.

- [ ] Tests with `httpx.MockTransport`: success returns `choices[0].message.content` and sends `Authorization: Bearer <key>` and `response_format={"type":"json_object"}`; a 429 with `retry-after: 2` then 200 → returns content and `sleep` called with 2; 429 four times → `LLMError` mentioning "rate limit"; 401 → `LLMError` mentioning "key"; no key anywhere → `LLMError` mentioning `GROQ_API_KEY`.
- [ ] Run → FAIL. Implement. Run → PASS. Commit.

### Task 5: Minutes generation

**Files:** Create `sabha/minutes.py`, `tests/test_minutes.py`.

**Interfaces — Consumes:** `Segment`, `Minutes`, `GroqClient.complete`, `LLMError`. **Produces:** `format_transcript(segments) -> str` (lines `[id] SPEAKER (mm:ss): text`); `parse_minutes(text: str, language: str, valid_ids: set[int]) -> Minutes`; `generate_minutes(segments, llm, language: str = "en") -> Minutes`; `MAX_TRANSCRIPT_CHARS = 20000`.

- [ ] Tests: `format_transcript` output exact for two segments; `parse_minutes` drops unknown `segment_ids`; accepts empty lists; JSON wrapped in ```json fences parses; `generate_minutes` with a fake LLM returning bad then good JSON → succeeds after one retry; bad twice → `LLMError`; transcript over `MAX_TRANSCRIPT_CHARS` → `LLMError` mentioning "too long" (splitting arrives in Phase 4); the system prompt names the target language and says to use empty lists rather than invent items.
- [ ] Run → FAIL. Implement. Run → PASS. Commit.

### Task 6: Pipeline

**Files:** Create `sabha/pipeline.py`, `tests/test_pipeline.py`.

**Interfaces — Produces:** `MeetingResult(segments: list[Segment], minutes: Minutes)`; `run(path, transcriber, llm, language="en", progress: Callable[[float, str], None] | None = None) -> MeetingResult`.

- [ ] Tests with fake transcriber + fake LLM on a generated tone WAV: returns segments and minutes; progress called with increasing fractions ending at 1.0; `AudioError` from a silent file propagates unchanged.
- [ ] Run → FAIL. Implement. Run → PASS. Commit.

### Task 7: Local Gradio app

**Files:** Create `sabha/render.py`, `app.py`, `tests/test_render.py`, `tests/test_app.py`; modify `README.md` (how to run).

**Interfaces — Produces:** `segments_table(segments) -> list[list]` (rows `[start "mm:ss", speaker, text]`); `minutes_markdown(minutes) -> str` (headings Summary / Decisions / Action items / Open questions; "None recorded." for empty lists; "not stated" for missing owner/deadline); `app.build_app(transcriber, llm) -> gr.Blocks`.

- [ ] Tests: table rows exact; markdown for empty minutes contains "None recorded." under each list heading; missing owner shows "not stated"; `build_app` with fakes returns a `gr.Blocks`.
- [ ] Run → FAIL. Implement; `AudioError`/`LLMError` shown to the user via `gr.Error`. Run → PASS.
- [ ] Manual check: `python app.py` with a SAPI two-voice English recording; when `GROQ_API_KEY` is set, minutes appear. Commit.
