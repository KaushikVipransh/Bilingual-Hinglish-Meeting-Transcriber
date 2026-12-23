# Project Status and Handoff

**Read this first** if you are joining the project or starting a new Claude session. It records what has been built, what was decided and why, and what comes next. The paper-facing companion is [PAPER_NOTES.md](PAPER_NOTES.md). Both are updated together at the end of every phase.

**Last updated:** 23 Dec 2026 · **Current phase:** Phase 4 (speakers and minutes) started early; Phase 2 (our own meetings still to collect)

## The project in one paragraph

**Sabha** is a final-year project: a web app that takes a recording of an Indian meeting where people mix Hindi and English (Hinglish), produces a transcript, and writes structured minutes (summary, decisions, action items with owner and deadline, open questions) in English, Roman Hinglish, Devanagari Hindi or Sanskrit. It comes with a research paper on three questions: does fine-tuning Whisper on code-switched speech help (RQ1), how do LLM minutes compare with a seq2seq baseline and how much do transcription errors hurt them (RQ2), and how does the system transfer to Sanskrit as a low-resource language (RQ3).

**Main question of the paper (agreed 19 Dec 2026):** When speech recognition gets Hinglish wrong, how much worse do the minutes get, and does fine-tuning fix it? Main metric: action-item F1.

![System architecture](architecture.png)

Key documents: [Project_Scope.pdf](../Project_Scope.pdf) · [Datasets.pdf](../Datasets.pdf) · [Implementation_Plan.md](Implementation_Plan.md) (roadmap, dates, owners) · [plans/](plans/) (detailed task list per phase)

## Phase status

| Phase | Planned dates | Status |
|---|---|---|
| 0. Setup | 11–20 Dec | **Code done.** Team tasks still open (see below) |
| 1. Basic working version | 21 Dec – 10 Jan | **Done 13 Dec** |
| 2. Data | 15 Dec – 31 Jan | **In progress.** MUCS blind test prepared on Kaggle (notebook 02, matches the local check); notebook 01 (train/test) done: 83.5 h training, 4.5 h validation, 5.2 h test. **The listening check failed: 13 of 50 training clips are bad**, so the sentence times were corrected (68.02 h training, 3.7 h validation). Second check: 3 of 30 random clips bad. HinglishMeet not started |
| 3. Speech recognition (RQ1) | 11 Jan – 21 Feb | **In progress.** Metrics and baselines done (Whisper-large-v3 best, T-WER 24.3% on the blind test). One-hour training trials work (T-WER on 200 validation clips): Whisper-small 78.8% to 25.5%, whisper-large-v3-turbo 29.4% to 18.9%. **Whisper-small fully trained** (68 h, 3 passes, 4.2 GPU hours): T-WER **10.0%** on the same 200 clips (10.7% on sentences not in training). On the **blind test: T-WER 21.0%**, better than large-v3 (24.3%) by 3.4 points [1.6, 5.1], and 4 times faster. **whisper-large-v3-turbo fully trained** (68 h, 1 pass, 8.8 GPU hours): blind test **T-WER 18.8%**, the best model, 5.6 points better than large-v3 [4.0, 7.0] and 2.2 better than fine-tuned small [1.5, 2.8]. Still to do: other test sets (MUCS test, HinglishMeet) |
| 4. Speakers and minutes (RQ2) | 1 Feb – 7 Mar | **Started early (23 Dec).** Speaker labels built: pyannote community-1 finds turns, each turn is transcribed as a clip. DER on the AMI test 17.0% (22.3% one speaker at a time, as the app uses). Short clips dropped and batching fixed: 5 minutes of meeting in 34 s on a T4. **Speakers live on the Space** (read-only `HF_TOKEN` secret): 2 minutes of a 4-speaker meeting in 9.1 GPU seconds. **Minutes for long meetings:** transcripts over 10,000 characters are split into pieces, summarised in English and merged in the chosen language; action items that point to no real line are dropped; the minutes show when each task was said. **Action-item matching rules written before any results** ([action_item_matching.md](action_item_matching.md)). Still to do: HinglishMeet DER, mBART GupShup baseline, error study, freeze prompts (7 Mar) |
| 5. App and deployment | 15 Feb – 21 Mar | **First deployment live** (moved earlier, 23 Dec): [huggingface.co/spaces/Vipranshkaushik/sabha](https://huggingface.co/spaces/Vipranshkaushik/sabha) on ZeroGPU with the fine-tuned turbo. Still to do: editing, export, speaker labels, long meetings |
| 6. Sanskrit (RQ3) | 8 Mar – 4 Apr | Not started |
| 7. Final evaluation | 5–25 Apr | Not started |
| 8. Paper and demo | 26 Apr – 20 May | Not started |

## What works now

- `python app.py` opens a local Gradio page at http://127.0.0.1:7860. The live app (https://huggingface.co/spaces/Vipranshkaushik/sabha) also labels speakers (SPEAKER_00, SPEAKER_01, ...); the laptop cannot load the speaker model, so there everyone is SPEAKER_00.
- Upload or record audio (WAV, MP3, FLAC, OGG; M4A/WebM only where PyAV works) → transcript from our **fine-tuned whisper-large-v3-turbo** (downloaded from Hugging Face on first use; `SABHA_ASR_MODEL` switches to another model, `SABHA_ASR_LANGUAGE` sets the decoding language, default `hi`) → Groq writes minutes in the chosen language. On the laptop CPU the 4-second test clip takes 28 s end to end.
- Changing the language after a run rewrites the minutes in about 10 s without transcribing again.
- Rejects silent, empty, corrupt, unsupported and over-30-minute files with clear messages.
- WER, CER and T-WER scoring (`evaluation/metrics.py`), checked on the real MUCS blind test.
- First results: three ready-made speech models scored on the full MUCS blind test (`results/baselines_mucs_blind.json`, table in PAPER_NOTES).
- 154 automatic tests (a few, with real Whisper models, only with `--runslow`); GitHub runs the fast ones on every push.
- Tested on one real 2.3-minute English meeting clip: 96 s on an 8-core laptop CPU, minutes produced in Sanskrit.

- Minutes for meetings of any length the app accepts: transcripts over 10,000 characters (about 10 minutes of talk) are split into pieces and merged; checked on Groq in all four languages with a 5-minute meeting split in two (3 calls, 4–27 s).
- Each action item shows when it was said ("said at 03:14, 03:23"); items that point to no transcript line are dropped.

**Not yet:** speaker names (labels only), export to PDF/DOCX; a real 30-minute meeting through the split-and-merge path has not been timed.

## Setup for a new teammate

1. Clone the repo. Create the virtual environment **outside OneDrive** (model libraries are about 1 GB):
   `python -m venv ~/.venvs/sabha`, activate it, then `pip install -e ".[asr,app,dev]"`.
2. Get a free Groq API key and set it as `GROQ_API_KEY` (Windows: `setx GROQ_API_KEY "key"`, then open a new terminal). Never put it in code or chat.
3. `pytest` runs the fast tests (no downloads, no key). `pytest --runslow` also runs the real Whisper model.
4. `python app.py` starts the app.

## Code map

| File | Responsibility |
|---|---|
| `sabha/schema.py` | Shared types: `Segment`, `ActionItem`, `Minutes`; language codes `en, hinglish, hi, sa` |
| `sabha/audio.py` | Load audio, convert to 16 kHz mono, validate (length, silence, format) |
| `sabha/diarize.py` | Speaker turns (pyannote, audio from memory), turns joined/split into clips of at most 30 s, `SpeakerTranscriber`; `pyannote_loads` decides whether the app can use speakers |
| `scripts/der_ami.py`, `notebooks/10_der_ami.ipynb` | DER on the 16 AMI test meetings on Kaggle, plus a 5-minute transcript with speakers |
| `sabha/gpu.py` | Runs transcription on ZeroGPU (`spaces.GPU`) with a time request in proportion to the recording; logs GPU time used; does nothing elsewhere |
| `space/`, `scripts/deploy_space.py` | The Space's card and requirements; `python scripts/deploy_space.py` publishes the app (needs `hf auth login`; sets the Groq key as a Space secret from the environment) |
| `sabha/asr.py` | Whisper transcription with anti-hallucination settings; `Transcriber` interface; `from_env` gives the app's model (fine-tuned turbo by default) |
| `sabha/llm.py` | Groq client: retries, rate limits, token settings |
| `sabha/minutes.py` | Prompts, JSON parsing, validation, splitting long transcripts and merging the pieces, action-item grounding, language-script check |
| `sabha/pipeline.py` | Runs audio → transcript → minutes |
| `sabha/render.py` | Turns results into the table and Markdown the app shows |
| `app.py` | Gradio web app |
| `training/mucs.py` | Read, clean, split and summarise MUCS; write manifests |
| `notebooks/01_prepare_mucs.ipynb` | Kaggle notebook that runs the above on the full corpus |
| `notebooks/02_prepare_mucs_blind.ipynb` | Same for the blind test; also saves the T-WER mapping and the official scorer |
| `sabha/script.py` | Text normalisation for mixed Devanagari/Roman text |
| `evaluation/metrics.py` | WER, CER, T-WER, bootstrap confidence intervals, and the loader for the MUCS English word mapping |
| `evaluation/asr_eval.py` | Transcribe a test manifest with any Whisper model (can be interrupted and continued) and score it |
| `training/align.py` | Finds when each sentence was really spoken (forced alignment) |
| `training/finetune.py` | Training data loader and LoRA training loop; continues after an interruption, keeps timestamps |
| `notebooks/04_store_mucs_audio.ipynb` | Keeps the training audio on Kaggle so GPU runs don't download it |
| `notebooks/05_align_mucs.ipynb` | Finds the true sentence times of all training recordings (about 2.2 GPU hours) |
| `notebooks/06_corrected_training_set.ipynb` | Builds the corrected manifests and a 40-clip listening sample. **Train on these, not on notebook 01's** |
| `notebooks/07_finetune.ipynb` | Fine-tunes Whisper with LoRA and compares before and after on validation clips |
| `notebooks/03_baselines.ipynb` | Kaggle GPU notebook: scores the ready-made models on the blind test |
| `tests/` | One test file per module; `fixtures/hello.wav` is a synthetic English clip |

## Decisions made, and why

| Decision | Why | Revisit if |
|---|---|---|
| Host on Hugging Face **ZeroGPU (Gradio)**, not Docker | Docker Spaces now need a paid plan; free accounts get up to 2 ZeroGPU Spaces | HF changes free tier again |
| **Groq `openai/gpt-oss-120b`**; no Gemini | Free; Gemini's free tier uses content to improve Google's products | Groq limits tighten (reported 100 requests/day from 14 Dec 2026) |
| Groq `reasoning_effort: low`, `max_completion_tokens: 4096` | At default effort ~70% of output was hidden reasoning; Sanskrit minutes hit the limit | Minutes quality drops noticeably |
| Whisper **long-form mode** with safeguards (no `chunk_length_s`) | Chunked mode looped "Thank you very much" 25× over music; long-form removed it | Fine-tuned model behaves differently |
| Audio read with `soundfile`; PyAV optional | Windows Smart App Control blocks PyAV's DLLs on the lead's laptop | Deploying to Linux (PyAV works there) |
| Minutes refuse empty transcripts | Prevents the LLM inventing minutes from nothing | Never |
| Hindi/Sanskrit minutes: **each** summary, decision, task and question must be ≥50% Devanagari letters, else one retry; after the retry, minutes with a Devanagari summary are kept even if a field is still English | Checking the summary alone missed merged minutes whose tasks stayed in English (23 Dec) | Needed for mixed technical vocabulary |
| **Long transcripts: pieces of at most 10,000 characters, each summarised in English, then one call merges them in the chosen language** (23 Dec) | Groq's free tier allows about 8,000 tokens a minute and Devanagari costs more tokens per character; English pieces are cheaper and avoid script retries on every piece | Groq limits change; merged minutes lose items |
| **Action items that cite no real transcript line are dropped** (23 Dec) | Every action item must be traceable to what was said (Phase 4 done-criterion); the matching rules need line ids | Too many real tasks lost |
| **Sanskrit minutes: prompt says "real Sanskrit, not Hindi", and minutes with more than 10% common Hindi words are retried once, then refused** (23 Dec) | Long Sanskrit minutes came out in Hindi (33.6% Hindi words) and passed the script check; real Sanskrit had 0–0.8%, Hindi 28–37% | A proper Sanskrit word check in Phase 6 |
| **Ask ZeroGPU for at most 200 s** (23 Dec) | ZeroGPU multiplies the request by 1.5 and refuses a free account's task above 300 s; a 29:50 upload asked for 288 s, became 432 s and was refused | ZeroGPU changes its factor |
| **Error study: diarize once, transcribe the same clips with each speech model** | Line ids and times are then identical in all three conditions, so only the words differ | — |
| Metric **T-WER**, as defined by the MUCS 2021 authors, using their mapping file | "MER" was ambiguous; MUCS writes the same word in both scripts. **It is published work: cite it, never claim it as ours** | — |
| **MUCS blind test is the main RQ1 test set**; the regular test is secondary | The authors report 33.9% of regular test sentences also occur in training, against 2.1% for the blind test; blind timings were corrected by hand | — |
| All speech models are tested with the **same safeguards as the app** (temperature fallback), language set to Hindi | Plain greedy decoding let Whisper-small repeat words endlessly, which would make the baseline look unfairly bad | — |
| **Correct the MUCS training times before fine-tuning** | 13 of 50 clips failed the listening check; 99% of the given times are whole seconds, so clips cut words. The MUCS authors also re-aligned and improved | — |
| **Fine-tune Whisper-small and whisper-large-v3-turbo** | Small shows the effect of training clearly; turbo has the better chance of beating large-v3 and being used in the app. Small done 21 Dec (3 passes), turbo 22 Dec (1 pass, all the quota allowed) | — |
| **Speaker labels with pyannote community-1, one speaker at a time; turns transcribed as clips** (23 Dec) | Free (CC BY 4.0, gated: terms accepted by the lead); reproduces its published AMI DER (17.0%). The fine-tuned Whisper's word times and long-form timestamps were unreliable, and it was trained on clips | NeMo or 3.1 if community-1 fails on Hinglish |
| **Speaker model on Kaggle from a private dataset copy** | Kaggle notebooks cannot easily use a Hugging Face token; the licence allows a copy | — |
| **Fine-tuned turbo is the model for the app** | Best on the blind test (18.8% T-WER); 3.9 GB and 30 minutes for 6.24 h of audio on a T4 | Fine-tuned small if hosting turns out too slow |
| **Fine-tuned turbo published publicly on Hugging Face under CC BY-SA 4.0** (23 Dec, lead's choice): [Vipranshkaushik/whisper-large-v3-turbo-hinglish](https://huggingface.co/Vipranshkaushik/whisper-large-v3-turbo-hinglish) | MUCS is CC BY-SA 4.0; whether trained weights must share its licence is unsettled, so we follow the strictest reading (Creative Commons' own guidance). The base model is MIT, so this is allowed. Public weights let others check the results and keep the app simple | Private repo with a token in the Space; adapter only; ready-made large-v3 in the app |
| **Training stops itself after `MAX_HOURS` (8) and saves a checkpoint**; a new run with the old one as input continues | Kaggle ends sessions after a fixed time; losing a 9-hour turbo run would cost a third of the weekly quota | — |
| Two scorers: ours for our tables, the authors' `compute_wer.py` for comparing with published numbers | Theirs keeps punctuation and skips empty references; ours does neither | — |
| Paper built around **how ASR errors affect minutes**; main metric action-item F1 | Better WER alone is a weak paper. General summary scores may hide the damage | Pilot shows action items cannot be matched reliably |
| **HinglishMeet = 12 meetings × 10 minutes** from YouTube, plus 2 development meetings | 2 hours of test audio to correct instead of 64; more meetings gives better statistics than a few long ones | Pilot takes too long |
| Kaggle notebooks are started from the laptop with the Kaggle command-line tool, as private runs | Runs do not depend on an open browser tab | — |
| Sanskrit framed as a **low-resource test case**, not a meeting language | Sanskrit isn't used in meetings | Mentor disagrees |
| Sanskrit data: **Vāksañcayaḥ** (main) + **Kathbath** (second test set); Itihāsa dropped | Itihāsa is epic verse, a poor match for modern minutes | — |
| Sanskrit minutes scored **automatically** (back-translation + BERTScore, word-validity rate, LLM-as-judge) | Team chose no human rating | Reviewers demand human validation |
| MUCS cleaning applies to **training data only**; the official test splits are never filtered | Keeps our test scores comparable with published ones | — |
| Validation = 5% of audio, whole recordings held out, seed 13 | The same recording in train and validation would inflate scores | — |
| Manifests store `start`/`end` in the full recording instead of cut clips | Avoids a second copy of the audio on Kaggle's limited disk | Loading is too slow in training |

## Open decisions

- **HinglishMeet test set:** recordings will come from **YouTube** (team's choice). Size settled (12 × 10 minutes, plus 2 for development). Still open: which videos, Creative Commons only or not. Recommended: release links and our annotations only, never the audio.
- **Licence for our code** (the repo has none; the Space card names none). MIT or Apache-2.0 are usual for student projects; the team's choice.

## Team actions still open (from Phase 0)

- [ ] Accept dataset terms on Hugging Face: IndicVoices, Kathbath, IndicConformer, pyannote
- [ ] Kaggle accounts with phone verification (GPU access)
- [ ] AIKosh sign-up (Vāksañcayaḥ); GupShup access form
- [ ] Read both reference papers fully, and DASHA (arXiv 2603.06373), the closest related work
- [x] Groq key created and set on the lead's laptop
- [x] Lead's Hugging Face account is over 30 days old (can host ZeroGPU)

## Known issues (deferred)

- `.m4a`/`.webm` files are fully decoded before the length check.
- Groq HTTP connection never explicitly closed.
- Sanskrit minutes: 1 of 10 runs on 23 Dec failed with "could not be read" (not reproduced; the user is asked to try again). Groq's free tier answered many calls with rate-limit errors; the retries handled them, but long meetings take 1–2 minutes for minutes.
- **Long Hinglish minutes kept English decisions and tasks** from the English pieces; only the summary was in Hinglish. No check exists for Roman Hinglish.
- Open questions sometimes quote line numbers ("line 30"), which mean nothing to a reader.
- **Free GPU quota limits recording length on the Space:** ZeroGPU multiplies the time asked for by 1.5. A 30-minute recording asks for 200 s, which counts as 300 s, all of a free account's 5 daily minutes; a visitor without an account (2 minutes) can do about 6 minutes of audio.
- Minutes summaries can include an invented sentence (seen once on a greeting-only clip). The error study measures supported statements.
- The number of action items varies between runs on the same transcript (1 to 6 across 10 runs on one 5-minute meeting); the error study runs each condition 3 times.
- On CPU, a 2.3-minute recording takes about 1.5 minutes; GPU deployment is the fix.

## Next steps

1. **HinglishMeet (team):** pick the 2 development meetings (links and a 10-minute section each). They unblock Hinglish DER, the minutes check in four languages and the Phase 4 done-criterion.
2. **Phase 4:** run the `midas/gupshup_h2e_mbart` baseline (English summaries only); build the scoring script from [action_item_matching.md](action_item_matching.md); write reference action items for the development meetings (two people, separately).
3. **Phase 4:** time a real 30-minute meeting through the split-and-merge path on the Space (Groq rate limits).
4. **Freeze prompts on 7 Mar.**

## How we work

- Work on a branch per phase; merge into `main` and push when the phase is done.
- Tests first: every change starts with a failing test.
- No Claude co-author lines in commits or pull requests.
- Never commit keys, `.env`, audio, datasets or model files (`.gitignore` covers these).
- At the end of every phase, update **this file and [PAPER_NOTES.md](PAPER_NOTES.md) in the same commit**.

## Changelog

| Date | Phase | What changed |
|---|---|---|
| 9–12 Dec 2026 | Planning | Scope, dataset list, implementation plan; Sanskrit reframed; free hosting switched to ZeroGPU |
| 12 Dec 2026 | 0–1 | Package skeleton, CI, audio, Whisper, Groq client, minutes, pipeline, Gradio app (42 tests) |
| 12–13 Dec 2026 | 1 fixes | Long-form Whisper safeguards (removed repetition loop), language rewrite on dropdown change, Devanagari check, Groq low reasoning effort (52 tests); merged to `main` |
| 19 Dec 2026 | 2 (part) | MUCS parser, cleaning, validation split, manifests and Kaggle notebook (64 tests) |
| 19 Dec 2026 | 3 (part) | WER, CER, T-WER; blind test chosen as main test set, with its own notebook; T-WER credited to its authors (95 tests) |
| 19 Dec 2026 | Planning | Main question and metric agreed; HinglishMeet size set; architecture diagram; first literature search; notebook 02 run on Kaggle |
| 20 Dec 2026 | 2–3 | Full MUCS prepared; baselines scored on the blind test; listening check failed (13/50); forced alignment and training code written; training times corrected and checked twice by ear; fine-tuning notebook; one-hour trials of Whisper-small and turbo (122 tests) |
| 21 Dec 2026 | 3 | Training stops cleanly at a time limit and continues from a checkpoint (123 tests); Whisper-small fully trained on 68 h: validation T-WER 10.0%; blind test T-WER 21.0% (large-v3 24.3%); notebook 03 scores fine-tuned models |
| 22 Dec 2026 | 3 | whisper-large-v3-turbo fully trained (1 pass): validation T-WER 9.7%, **blind test 18.8%**, the best model |
| 23 Dec 2026 | 3 | Fine-tuned turbo published on Hugging Face (CC BY-SA 4.0) with a model card; checked it gives the same transcripts on the laptop as on Kaggle |
| 23 Dec 2026 | 3 | **App switched to the fine-tuned turbo** in Hindi mode; model and language settable by environment variables (127 tests) |
| 23 Dec 2026 | 4 (early) | Speaker labels: pyannote community-1 (private Kaggle copy of the model), turns transcribed as clips; laptop falls back to one speaker; **DER on AMI 17.0% / 22.3%** (146 tests) |
| 23 Dec 2026 | 4 (early) | Clips under 0.5 s dropped, clip batching shared with the blind-test scoring (5 times faster); **speakers deployed on the Space** |
| 23 Dec 2026 | 4 (early) | Minutes for long meetings (split, summarise in English, merge), action items without a real line dropped, times shown, per-field script check, string line ids accepted; action-item matching rules written (154 tests) |
| 23 Dec 2026 | 4 (early) | English check on a 30-minute GitLab meeting (notebook 12, Kaggle T4): 7 speakers, 0.166 s per audio second; minutes in four languages; found the GPU request bug (fixed: at most 200 s) and that long Sanskrit minutes drift into Hindi (155 tests) |
| 23 Dec 2026 | 4 (early) | **Sanskrit minutes no longer come out in Hindi:** Sanskrit rule in the prompts, Hindi-word check with one retry (160 tests); 9 of 10 runs on Groq real Sanskrit, 1 unreadable |
| 23 Dec 2026 | 5 (early) | **Deployed to a ZeroGPU Space**; transcription on the GPU only, GPU time requested from a measurement (10-min recording: 78.4 s), Groq key as a Space secret (135 tests) |
