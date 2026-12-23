# Sabha: Phase-by-Phase Implementation Plan

**Goal:** A deployed, free-to-run web app that turns Hinglish meeting recordings into transcripts and minutes, plus a research paper answering RQ1–RQ3.

**Main research question (agreed 19 Dec 2026):** When speech recognition gets Hinglish wrong, how much worse do the minutes get, and does fine-tuning fix it? Main metric: **action-item F1**.

**Architecture:** [architecture.png](architecture.png)

**Source documents:** [Project_Scope.pdf](../Project_Scope.pdf), [Datasets.pdf](../Datasets.pdf). Where this plan differs, see "Changes from the scope".

**How to use this plan:** This is the roadmap. At the start of each phase we write a short detailed task list for that phase only. A phase is finished when every line of its "Done when" list is true.

## Phases at a glance

| Phase | Dates | Result | Lead |
|---|---|---|---|
| 0. Setup | 11–20 Dec | Accounts, repo, tools working | All |
| 1. Basic working version | 21 Dec – 10 Jan | One recording goes in, minutes come out | C |
| 2. Data | 15 Dec – 31 Jan (parallel) | MUCS prepared, HinglishMeet recorded | D |
| 3. Speech recognition (RQ1) | 11 Jan – 21 Feb | Fine-tuned Hinglish model | A |
| 4. Speakers and minutes (RQ2) | 1 Feb – 7 Mar | Speaker labels, reliable minutes | B |
| 5. App and deployment | 15 Feb – 21 Mar | Public link | C |
| 6. Sanskrit (RQ3) | 8 Mar – 4 Apr | Sanskrit results | D |
| 7. Final evaluation | 5–25 Apr | All numbers for the paper | A + B |
| 8. Paper and demo | 26 Apr – 20 May | Submission | All |
| Buffer | 21–31 May | Spare time for delays | All |

**Roles** (assumes four people): **A** speech recognition, **B** minutes and LLM, **C** app and deployment, **D** data, Sanskrit and paper lead.

## Changes from the scope

Checked on 11 Dec 2026; the scope PDF and README were updated to match on 12 Dec.

| Scope says | Problem | Plan |
|---|---|---|
| FastAPI in Docker on free Hugging Face Spaces | Docker Spaces now [need a paid plan](https://huggingface.co/docs/hub/en/spaces-overview) | A **Gradio app on ZeroGPU**: free accounts get [up to 2](https://huggingface.co/docs/hub/en/spaces-zerogpu), with a real GPU |
| React, Vercel, Supabase login | Extra parts that the free setup does not need | Gradio provides the interface. Nothing is stored; users download their minutes. React and login become stretch goals |
| Groq or Gemini | Gemini's free tier uses content to improve Google's products. Groq's free tier no longer lists Llama | **Groq with `gpt-oss-120b`**. No Gemini for real recordings |
| "MER" metric | Ambiguous: it also means "match error rate" | **T-WER** (Diwan et al., 2021): WER that accepts an English word in either script |

**Free hosting limits to design around:**
- The Hugging Face account must have a verified email and be **more than 30 days old** to host a ZeroGPU app.
- Each visitor gets 5 GPU minutes a day if logged in to Hugging Face, 2 if not.
- Groq allows 8,000 tokens a minute and 200,000 a day. Long transcripts must be sent in pieces. Third-party reports say requests drop to 100 a day from 14 Dec; check the Groq console.

## Rules for the whole project

- No paid services, and no bank card on any account.
- Tokens go in Kaggle or Hugging Face **Secrets**, never in code or GitHub.
- No datasets, recordings or model files in GitHub or the OneDrive folder.
- Uploaded audio is deleted after processing.
- **HinglishMeet test meetings are never used for training or prompt tuning.** Otherwise the paper's results are invalid.
- Every experiment saves its settings, random seed and scores to `results/`.

## Code structure

```
app.py                 Gradio app
sabha/
  schema.py            shared data types (below)
  audio.py             load, convert to 16 kHz mono, validate
  diarize.py           who spoke when (pyannote)
  asr.py               speech to text (Whisper)
  align.py             match words to speakers
  script.py            Devanagari ↔ Roman, text normalisation
  llm.py               Groq calls: pacing, retries
  minutes.py           transcript to minutes
  export.py            PDF and DOCX
  pipeline.py          runs all steps in order
evaluation/            WER, T-WER, DER, summary scores, bootstrap
notebooks/             Kaggle: data preparation, training, evaluation
data/                  manifests and templates only
results/               scores from each experiment
tests/
```

These types are fixed first so that four people can work at the same time:

| Type | Fields |
|---|---|
| `Segment` | `id, start, end, speaker, text` |
| `ActionItem` | `task, owner (or none), deadline (or none), segment_ids` |
| `Minutes` | `language, summary, decisions[], action_items[], open_questions[]` |

`segment_ids` links each action item to where it was said, which lets us check that the LLM did not invent it.

---

## Phase 0: Setup (11–20 Dec)

- [ ] **All:** create Hugging Face accounts **now** and verify the email (the 30-day clock starts today)
- [ ] **All:** Kaggle accounts, phone-verified (needed for GPU access)
- [ ] **A:** accept the terms for IndicVoices, Kathbath, IndicConformer and pyannote; create a read token
- [ ] **B:** Groq account and key; confirm limits in the console
- [ ] **D:** AIKosh sign-up; send the GupShup form
- [ ] **D:** ask the mentor about consent or ethics approval for recordings, and the target venue and deadline
- [ ] **C:** create the code structure, `schema.py`, and automatic tests on GitHub
- [ ] **D:** read both reference papers fully and check our novelty claims (see Risks)
- [x] **All:** update Project_Scope.pdf and the README with the changes above

**Done when:** every teammate can run the tests; a Kaggle notebook runs on GPU; the mentor has agreed to this plan.

## Phase 1: Basic working version (21 Dec – 10 Jan)

Connect every step using ready-made models before improving any of them.

- [ ] **C:** `audio.py`: accept WAV, MP3 and M4A; reject empty, corrupt or over-30-minute files with a clear message
- [ ] **A:** `asr.py`: ready-made `whisper-small` with timestamps
- [ ] **B:** `llm.py` and `minutes.py`: one prompt that returns `Minutes`
- [ ] **C:** `pipeline.py` and a local Gradio page
- [ ] **D:** record one 10-minute trial meeting

**Done when:** the trial meeting produces a transcript and minutes on a Kaggle notebook or laptop.

## Phase 2: Data (15 Dec – 31 Jan, alongside Phases 1 and 3)

**Public data (A)**
- [x] Download MUCS Hindi-English on Kaggle; listen to 50 clips to check that audio and text match (13 bad)
- [x] Correct the sentence times, then listen to a new sample (3 of 30 bad)
- [x] Keep the official test split untouched; hold out 5% of training as validation, split by recording
- [ ] Save manifests (`audio_path, text, duration, split`)

**HinglishMeet (D leads, everyone contributes)** — decided 19 Dec 2026
- [ ] Choose **12 test meetings** from YouTube, one 10-minute section from each, with several speakers and real decisions or tasks; plus **2 extra meetings for development** (prompt tuning)
- [ ] Record each video's link, section times and licence. We release links and annotations, never audio
- [ ] Transcription guide: Hindi words in Devanagari, English words in Roman; rules for fillers and overlap
- [ ] **Do the 2 development meetings first**, time the work, fix the guide
- [ ] Correct a draft from a model we are not testing (such as IndicConformer), with speaker labels: 2 hours of test audio in total
- [ ] Write reference minutes: each action item with task, owner, deadline and transcript lines; a second person checks each one
- [ ] Choose 2–3 full-length meetings to test the app only (no transcripts needed)

**Done when:** MUCS manifests load without errors; all 14 meetings have links, transcripts and reference minutes.

## Phase 3: Speech recognition, RQ1 (11 Jan – 21 Feb)

- [x] `script.py` and `evaluation/`: WER, CER and T-WER, with hand-checked tests
- [ ] **Baselines** on MUCS blind test (main, **done 20 Dec**), MUCS test and HinglishMeet development: `whisper-small`, `whisper-large-v3`, IndicWhisper (Hindi)
- [ ] LoRA fine-tune `whisper-small` on MUCS: first on 1 hour of data to prove it works (**done 20 Dec**), then all of it
- [ ] Save a checkpoint every 500 steps, because Kaggle sessions end without warning
- [ ] Error analysis: where in the sentence switches fail, English words, names
- [ ] Stretch: fine-tune `whisper-large-v3-turbo`

**The key comparison is fine-tuned small against ready-made small.** Ours may not beat `large-v3`, which is a far bigger model. That is still a publishable result. The app uses whichever model does best on development data.

**Done when:** the results table has all models; fine-tuned small beats ready-made small on MUCS validation; weights are saved privately on Hugging Face.

## Phase 4: Speakers and minutes, RQ2 (1 Feb – 7 Mar)

- [ ] `diarize.py` and `align.py`; measure DER on AMI test and HinglishMeet development
- [x] `minutes.py`: split long transcripts, summarise pieces, merge; validate output and retry once if malformed
- [x] Minutes in English, Roman Hinglish, Hindi and Sanskrit
- [x] Check every action item against its `segment_ids`; show "not stated" for a missing owner or deadline
- [ ] **Baseline:** the published `midas/gupshup_h2e_mbart` model (English summaries, so compare in English only)
- [ ] **Error study:** generate minutes from (a) hand-corrected, (b) ready-made and (c) fine-tuned transcripts; compare **action-item F1** (task, owner, deadline), names and numbers kept, supported statements. General summary scores alone may hide the damage (CHiME review, see PAPER_NOTES)
- [ ] Write the action-item matching rules before seeing any results; two people check a sample of matches (rules written 23 Dec: [action_item_matching.md](action_item_matching.md); the check comes with the error study)
- [ ] **Freeze prompts on 7 Mar**

**Done when:** both development meetings produce valid minutes in four languages; every action item points to a real transcript line.

## Phase 5: App and deployment (15 Feb – 21 Mar)

- [ ] **In mid-January, as soon as the account is 30 days old:** deploy a test app to ZeroGPU and time a 20-minute recording
- [ ] Upload or record; progress display; editable transcript; rename speakers
- [ ] Minutes view with language choice; regenerate after edits; PDF and DOCX export (correct Devanagari)
- [ ] Split GPU work into short calls; friendly messages for quota or rate limits
- [ ] Privacy notice: transcript text is sent to Groq
- [ ] Five outside testers; fix what blocks them
- [ ] Correction-time study: time people correcting our minutes against writing their own
- [ ] Stretch: ask questions about the meeting; React interface; login

**If ZeroGPU does not work:** use a teammate's older account, then the app on a laptop with a temporary public Gradio link. Keep a recorded demo video either way.

**Done when:** someone outside the team processes a 20-minute recording from the public link without help.

## Phase 6: Sanskrit, RQ3 (8 Mar – 4 Apr)

Limited to four weeks. If it overruns, we report what we have.

- [ ] Test `whisper-small`, `whisper-large-v3`, IndicWhisper (Hindi), IndicConformer on Vāksañcayaḥ and Kathbath Sanskrit test sets
- [ ] Add IndicWhisper (Sanskrit) as a **reference only**: it was trained on Vistaar data, which includes Kathbath, so it is not a fair "unseen" test
- [ ] Small LoRA fine-tune on Vāksañcayaḥ; retest on both. Compare with Sadhukhan & Punyeshwarananda (2025), who report 19.85% WER for fine-tuned Whisper-small
- [ ] Generate Sanskrit minutes for the 12 test meetings; run the three automatic checks
- [ ] **Test the checks:** score deliberately broken Sanskrit too. A check that cannot tell good from broken is dropped

**Done when:** the Sanskrit results table is complete and 50 errors are sorted into types (sandhi, compounds, other).

## Phase 7: Final evaluation (5–25 Apr)

- [ ] Freeze all models and prompts, then run the 12 test meetings **once**
- [ ] RQ1: WER, CER, T-WER for all models
- [ ] RQ2: action-item F1 (main), supported statements, ROUGE-L, BERTScore; three transcript sources; LLM against mBART
- [ ] Human ratings for Hinglish minutes: 3 or more raters outside the team, not told which system made which
- [ ] System: processing time and memory
- [ ] 95% confidence intervals, by bootstrap over meetings

**Done when:** one command or notebook rebuilds every table in the paper.

## Phase 8: Paper and demo (26 Apr – 20 May)

Writing starts early so that May is for polishing:

| By | Section |
|---|---|
| 31 Jan | Related work |
| 28 Feb | Data and speech recognition method |
| 31 Mar | Minutes method, system description |
| 25 Apr | Results |
| 10 May | Full draft to mentor |
| 20 May | Submission, final demo |

- [ ] Limitations section: YouTube meetings, small test set, automatic Sanskrit scoring
- [ ] Release what consent and licences allow; check each dataset's licence before publishing weights
- [ ] Rehearse the demo twice; keep a backup video

**Done when:** the paper is submitted, the public link works, and the README explains how to run everything.

---

## Input problems the app must handle

Each gets an automatic test in the phase shown.

| Situation | Expected behaviour | Phase |
|---|---|---|
| Silent or nearly silent recording | "No speech found", not invented text (Whisper is known for this) | 1 |
| Meeting with no decisions or tasks | Says "none", does not make them up | 4 |
| Two people talking at once | Transcript continues; speaker may be marked uncertain | 4 |
| Groq limit reached mid-meeting | Transcript is kept; user can retry the minutes | 5 |
| Same person heard as two speakers | User can rename or merge them | 5 |

## Main risks

| Risk | Response |
|---|---|
| Transcribing HinglishMeet takes too long | Do the 2 development meetings first and time them; only 10 minutes per meeting |
| Free services change again | Recheck limits at the start of each phase; keep the laptop fallback |
| Fine-tuning does not help | Report it honestly and analyse why; the app uses the best ready-made model |
| Minutes barely change when the transcript gets worse | Likely for general summary scores; measure action items, names and numbers, and report the result either way |
| Our "first" claims are wrong | First search done 19 Dec (PAPER_NOTES section 3); repeat before submission. Shetty et al. already discuss an LLM correcting ASR errors, so cite them in the error study |
| GupShup refused | Already handled: the plan uses the published model, not the data |

**If we run out of time, cut in this order:** React and login, question answering, large-model fine-tuning, Sanskrit fine-tuning, half of HinglishMeet. **Never cut:** the working app, the RQ1 comparison, or the untouched test set.
