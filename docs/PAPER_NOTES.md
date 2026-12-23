# Paper Notes

Material for writing the research paper. Engineering status lives in [PROJECT_STATUS.md](PROJECT_STATUS.md); both files are updated together at the end of every phase.

**Last updated:** 23 Dec 2026, during Phases 2 and 3

**How to read this file:** each item is marked by how firm it is.
- **[Fact]** checked against a source or our code.
- **[Plan]** intended method, not yet carried out.
- **[Observation]** something we saw once or a few times. Not a result: no test set, no statistics. Use only as motivation or as an anecdote.
- **[Result]** measured on a defined test set with the planned metrics.

---

## 1. Working title and framing

**Title (from the project brief):** Bilingual Hinglish Meeting Transcriber and Minutes Generator using Speech Recognition and Large Language Models

**One-sentence pitch:** An end-to-end, free-to-run system that turns code-switched Hindi-English meetings into structured minutes, with a study of how fine-tuning speech recognition affects minutes quality and how the pipeline transfers to Sanskrit.

## 2. Problem and motivation

- **[Fact]** Indian professional meetings often switch between Hindi and English within a sentence (code-switching), and Hindi appears in both Devanagari and Roman script.
- **[Fact]** Common meeting tools are built mainly for English.
- **[Observation]** Off-the-shelf Whisper-small, in the Hugging Face chunked mode, produced a repetition loop over background music: "Thank you very much" 25 times in about 25 seconds of a 2.3-minute meeting clip. It also mis-heard words ("Good" as "Grid. Uh"). Errors like these flow into the minutes.
- **[Observation]** The LLM added a sentence not supported by the transcript ("the agenda was briefly discussed") when given a greeting-only clip. Minutes faithfulness needs checking, not just fluency.

## 3. Related work: the two reference papers

**Gopi Krishna & Thilagam, IEEE AIC 2026**, "Multilingual Speech-to-Text and Automated Meeting Summarization Using NLP and Machine Learning" (DOI 10.1109/AIC70896.2026.198). **[Fact]** from pages 1 and 5 (pages 2–4 and 6–7 not yet read):
- Seven-stage pipeline: Whisper Large-v3, pyannote 3.1 diarization, LLaMA-3.3-70B summarization and sentiment, two-stage regex + LLM action-item extractor, FAISS retrieval (RAG), Flask/Angular app.
- Reports WER 5.34%, diarization accuracy 91.3%, summary BERTScore-F1 0.891, action-item F1 0.877, RAG factual accuracy 84.7%; under 90 s for a 30-minute meeting on one T4 GPU.
- **The authors state all numbers come from just three recordings and should be treated as pilot data.**
- Uses Google Translate API for 16 output languages.

**Shetty et al., SCRS 2026**, "Multilingual Meeting Transcription and Summarization Using Machine Learning" (DOI 10.56155/978-81-975670-2-5-5). **[Fact]** from the full text:
- Whisper Large-v3 (Turbo) for transcription, Llama 3 via the Groq API for abstractive summaries in regional scripts.
- Evaluated on AI4Bharat Kathbath (Kannada, Punjabi) and the IIT Bombay Hindi-English code-switching corpus.
- Reports Hindi-English WER 12.1%, ROUGE-L 0.77.
- No fine-tuning; no diarization (listed as future work; cross-talk hurt results).
- Observes "generative correction": the LLM repaired some ASR errors in its summaries. **Cite this in our error-propagation study (RQ2).**

**First literature search, 19 Dec 2026 [Fact]** (web search plus the relevant passages of each paper, not full readings; repeat before submission):
- **DASHA, Baroudi et al., arXiv 2603.06373: the closest work, read it fully.** Hindi-English doctor-patient conversations (DISPLACE-M), diarization + speaker-attributed ASR + LLM extraction of medical conditions. Swapping modules with the extractor fixed: better ASR alone raises ROUGE-1 from 25.16 to 27.90, better diarization alone lowers it to 23.72, both give 28.97. **So we cannot claim to be first to measure how ASR quality affects LLM output on Hinglish speech.**
- **CHiME-7/8 review, Cornell et al., arXiv 2507.18161:** meeting summarization is highly robust to transcription errors; only G-Eval correlated moderately with them. **Expect small differences in general summary scores.**
- **MEDSAGE, Binici et al., arXiv 2408.14418:** summary quality falls gradually as more ASR-like errors are injected (medical dialogues).
- **Kirstein et al., arXiv 2404.11124:** common automatic metrics correlate weakly to moderately with human judgement of meeting summaries. Supports using action-item F1 and human checks.
- **OSynth, Otter.ai, arXiv 2610.29319:** synthetic English meetings; scores action-item assignees, names and numbers. Useful model for our metric definitions.
- **Havare et al., arXiv 2601.15339:** speech-to-text errors degrade code question answering in Indic languages.
- **CS-Sum, arXiv 2505.13559:** summarising code-switched dialogue (Mandarin, Tamil, Malay with English), text only.
- **Sadhukhan & Punyeshwarananda, arXiv 2501.10024:** fine-tuned Whisper on Vāksañcayaḥ, WER 19.85% (small), 15.42% (medium). **Fine-tuning Whisper for Sanskrit is not new;** it is our comparison point for RQ3.
- No public dataset of Hinglish meetings with minutes turned up.

**Gap we address [Plan]:** multi-person Hinglish **meetings**, scored on whether **action items, owners and deadlines** survive speech recognition errors, comparing hand-corrected, ready-made and fine-tuned transcripts of the same meetings. Our search found no work doing this; write "to our knowledge", not "first".

**Diwan et al., MUCS 2021, Interspeech 2021** (source of our main ASR data). **[Fact]** from the paper:
- **Defines T-WER**: an English reference word also counts as correct when written in its native-script transliteration. **This is prior work; we use it and must not claim it.** Emond et al. (SLT 2018) proposed the related toWER.
- Sentence overlap with training (Hindi-English): **33.9% for the test set, 2.1% for the blind test**.
- Training timestamps are partly misaligned. Re-aligning them improved their transformer from 27.7 to 25.9 WER (test) and 33.65 to 31.19 (blind).
- No real speaker information; each tutorial is treated as one speaker.
- Hindi-English blind test, re-aligned training data, WER / T-WER: GMM-HMM 24.66 / 22.72, TDNN 29.03 / 26.20, Transformer 31.19 / 29.80. Later work (arXiv 2203.16578) reports 21.77 / 20.75.

Other works to cite (from planning): Whisper (Radford et al.), IndicWhisper/Vistaar (Bhogale et al., Interspeech 2023), MUCS 2021 (Diwan et al., Interspeech 2021), GupShup (Mehnaz et al., EMNLP 2021), QMSum (Zhong et al., 2021), MeetingBank (Hu et al., 2023), IndicVoices (2024), Vāksañcayaḥ (Adiga et al., ACL Findings 2021).

## 4. Research questions and planned contributions

**Main question (agreed 19 Dec 2026):** When speech recognition gets Hinglish wrong, how much worse do the minutes get, and does fine-tuning fix it?

**Hypothesis [Plan]:** general summary scores change little when the transcript gets worse, but action items, owners, names and numbers suffer. Any outcome is reportable.

- **RQ1:** How much does fine-tuning Whisper on code-switched data reduce errors on Hinglish meetings, compared with zero-shot Whisper large-v3 and IndicWhisper?
- **RQ2:** Do LLMs write better Hinglish minutes than a fine-tuned seq2seq baseline (mBART on GupShup), and how much do ASR errors degrade those minutes?
- **RQ3 (exploratory):** Sanskrit is not a meeting language, so we use it as a low-resource test case: how well do Hindi-trained ASR models handle spoken Sanskrit, and can LLMs write usable Sanskrit minutes of Hinglish meetings?

**Planned contributions:** Whisper fine-tuned on Hinglish, scored with the existing T-WER metric; HinglishMeet test set (12 × 10 minutes, from YouTube); error-propagation study; Sanskrit transfer study; a deployed system running entirely on free services.

## 5. Data

| Dataset | Role | Notes |
|---|---|---|
| MUCS 2021 Hindi-English (OpenSLR 104) | ASR fine-tuning + test (RQ1) | 89.86 h train, 5.18 h test, tech lectures, 16 kHz; **CC BY-SA 4.0** (check what share-alike means for released weights) |
| MUCS 2021 Hindi (OpenSLR 103) | Extra Hindi data | 95.05 h train, 5.55 h test |
| Vistaar / IndicWhisper | Baseline model and Hindi test sets | IndicWhisper Hindi avg WER 13.6% on Vistaar Hindi (reported) |
| IndicVoices | Conversational Hindi | 7,348 h, 22 languages; CC BY 4.0 |
| GupShup | Hinglish summary baseline | 6,800+ conversations; access by form; fallback: published `midas/gupshup_*` models |
| AMI | Diarization (DER) | ~100 h English meetings |
| QMSum, MeetingBank | Minutes structure; long meetings | 232 meetings / ~1,366 meetings |
| Vāksañcayaḥ | Sanskrit ASR (RQ3) | ~78 h; CC0 |
| Kathbath (Sanskrit) | Second Sanskrit test set | IndicWhisper-Sanskrit was trained on Vistaar data that includes Kathbath, so it is a reference only, not an unseen test |
| HinglishMeet (ours) | Final end-to-end test | 12 test meetings × 10 min + 2 development meetings, from YouTube; release links + annotations, not audio |

**MUCS Hindi-English test split, measured by us [Fact]:** 3,136 utterances, 30 recordings, 30 speaker IDs (one per tutorial, not verified speakers), 5.18 h. Utterance length 1.0–41.0 s, median 5.0 s. 37,611 words: 75.0% contain Devanagari, 24.1% are Roman. 80% of utterances (2,509) mix both scripts. 244 utterances repeat a sentence found elsewhere in the split.

**Inconsistent spelling in the MUCS references [Fact]:** the same English word appears in both scripts in the test transcripts, so plain WER penalises correct words. This is why we report T-WER as well.

| Word | Devanagari count | Roman count |
|---|---|---|
| tutorial | 45 | 227 |
| click | 266 | 440 |
| file | 71 | 128 |
| window | 17 | 67 |
| type | 36 | 93 |
| command | 11 | 9 |

**Training-data cleaning [Fact]:** drop utterances that are empty, under 0.5 s, over 30 s, or whose text rate is below 2 or above 30 characters per second (a sign of wrong timing). Validation is 5% of the audio, split by whole recordings (seed 13). The test split is not filtered.

**MUCS Hindi-English blind test, our main RQ1 test set, measured by us [Fact]:** 4,034 utterances, 35 recordings, 6.24 h, median 5.0 s, longest 37.0 s. 47,764 words: 65.8% contain Devanagari, 32.0% are Roman. 8 references are empty. No recordings shared with the regular test. The authors' mapping has 1,315 Devanagari spellings, each with one English word. Only 20 blind reference words are English in Devanagari by that mapping, against 1,973 in the regular test. The mapping was built for the blind test, so it covers 82.5% of Roman words there (12,601 of 15,279) and 64.0% in the regular test (5,826 of 9,098): **T-WER on the regular test is less complete.**

**Full corpus as prepared [Fact]** (Kaggle run, 19 Dec 2026): the original training split has 52,825 utterances, 521 recordings, 89.55 h (OpenSLR states 89.86 h). Cleaning removed 384 utterances (0.7%): 272 with too little text for the audio, 56 with too much, 56 over 30 s.

| Part | Utterances | Recordings | Hours | Words | Devanagari / Roman |
|---|---|---|---|---|---|
| Training | 49,680 | 495 | 83.52 | 597,935 | 73.8% / 24.8% |
| Validation | 2,761 | 26 | 4.47 | 32,324 | 74.0% / 24.7% |
| Test | 3,136 | 30 | 5.18 | 37,611 | 75.0% / 24.1% |

**Timing quality [Fact]:** 49,255 of 49,680 training clips (99%) start and end on whole seconds, with no gap between neighbours in the 50 clips checked. A Hindi speaker listened to 50 random training clips: **13 (26%) did not match their text.** Bad and good clips look alike in length and speaking rate, so filtering on those cannot remove them. The blind test also uses whole seconds (4,010 of 4,034); in four blind recordings checked with forced alignment, 1–13% of sentences ran more than 0.1 s past a given start or end.

**Timing correction [Fact; run on all 521 recordings, 20 Dec 2026]:** forced alignment of each whole recording with its full text, using the MMS-300m CTC aligner (`MahmoudAshraf/mms-300m-1130-forced-aligner`, CC BY-NC 4.0, used only to find times). Text is romanised with uroman; numbers match any sound. A sentence may move up to 5 s. Clips get up to 0.2 s of silence each side and never overlap. Check: shifting the given times by up to ±1.5 s gave the same answer for 97–100% of sentences in three recordings.
- 52,823 of 52,825 sentences were placed. Speech ran more than 0.1 s past the given start or end in **29.4%** of them.
- Agreement with the listening check: past the given times by more than 0.1 s in **12 of the 13 clips judged bad and 5 of the 37 judged good**. The listener did not see the alignment.
- Second listening check, same listener, 40 corrected clips (cut-off then -2.5): **3 of 30 random clips bad (10%), down from 13 of 50 (26%)**, and 3 of the 10 weakest matches bad. With so few clips the true rates are uncertain, and the listener knew the clips had been corrected.
- 4 of these 6 bad clips scored below -2.25, so the cut-off was raised to **-2.25**. It was chosen on training clips only.
- **Corrected training set: 47,622 clips, 68.02 h, 495 recordings. Validation: 2,678 clips, 3.7 h**, the same 26 recordings as before. Hours fall mostly because silence between sentences is no longer included.
- Removed: 2,383 sentences below the cut-off, 110 with too little text for the audio, 21 over 30 s, 9 too short, 2 not placed.

**Overlap between original training and test [Fact]:** no shared recordings or speaker IDs. 1,303 of 3,136 test utterances (41.5%) have exactly the same text as a training utterance. The MUCS paper reports 33.9%; it does not match our count, and the cause is not established (the way of counting may differ). Both support using the blind test as the main test.

## 6. Method (as implemented so far)

**Pipeline [Fact]:** audio → 16 kHz mono → speaker turns (pyannote community-1, one speaker at a time) → each turn, joined across pauses up to 1 s and split into parts of at most 30 s (clips under 0.5 s dropped), transcribed as a clip by the fine-tuned Whisper in batches of 16 with the same decoding code that scored the blind test → LLM minutes as JSON → web app. Without the speaker model (e.g. on the lead's laptop, where Smart App Control blocks a library it needs), Whisper's long-form mode with one speaker.

**Why clips per speaker turn [Fact]:** the fine-tuned model was trained and tested on clips of at most 30 s. In a check on 150 s of joined validation audio (23 Dec 2026, n = 1), its word timestamps repeated and garbled words and took 179 s on a T4, and long-form decoding produced junk at window edges ("tttttttk…"). Same approach as WhisperX-style pipelines.

**Audio [Fact]:** formats WAV/MP3/FLAC/OGG (M4A/WebM via PyAV where available); reject > 30 min; reject RMS < 0.001 as silent; resample with polyphase filtering.

**ASR [Fact]:** the app uses our fine-tuned `whisper-large-v3-turbo` (Section 7b) with language token `hi` (until 23 Dec 2026: ready-made `openai/whisper-small`, which observations O1–O6 used), Hugging Face transformers, **sequential long-form decoding** (no fixed 30 s chunking) with: `condition_on_prev_tokens=False`, `compression_ratio_threshold=1.35`, `logprob_threshold=-1.0`, `no_speech_threshold=0.6`, temperature fallback (0.0, 0.2, 0.4, 0.6, 0.8, 1.0). Consecutive identical segments are collapsed.

**Minutes [Fact]:**
- LLM `openai/gpt-oss-120b` via Groq, temperature 0.2, JSON mode, `reasoning_effort=low`, `max_completion_tokens=4096`.
- Transcript lines given as `[id] SPEAKER (mm:ss): text`.
- Output schema: summary, decisions, action items (task, owner or null, deadline or null, `segment_ids`), open questions.
- Prompt rules: use only the transcript; empty lists instead of invented items; null for unstated owner or deadline.
- **Long transcripts (from 23 Dec 2026):**
  - a transcript over 10,000 characters (about 10 minutes of talk) is split on line boundaries into pieces of at most 10,000 characters
  - each piece is summarised with the same prompt, in English
  - one more call merges the piece minutes (JSON, in order, with each part's time span) into the final minutes in the chosen language
  - the merge prompt asks it to list a repeated task once with the line ids of both, copy line ids exactly, drop open questions a later part answers, keep names, numbers and dates, and translate every field
  - reason: Groq's free tier allows about 8,000 tokens a minute, and Devanagari text costs more tokens per character
- **Grounding check:** `segment_ids` that do not exist in the transcript are removed (ids given as strings are read as numbers), and **an action item left with no real line is dropped**. The app shows the time of each cited line.
- **Script check:** for Hindi and Sanskrit, **each** summary, decision, task and open question must be at least 50% Devanagari letters (owners are not checked), else one retry with a reminder. After the retry, minutes whose summary is Devanagari are kept even if a field is still English; otherwise an error.
- **Sanskrit, not Hindi (from 23 Dec 2026):** the prompts for Sanskrit say to write real Sanskrit, not Hindi, with example Sanskrit verb forms and the Hindi words to avoid. Minutes in which more than 10% of the Devanagari words are common Hindi function words (है, में, की, का, के, को, से, किया, जाएगा, …; 57 words) are retried once with a reminder, then refused. The threshold comes from our own outputs: Hindi minutes 28–37%, Sanskrit 0–0.8% (4 Hindi and 4 Sanskrit sets of minutes from 23 Dec and earlier, plus the failed 30-minute Sanskrit at 33.6%). This is a guard against Hindi, not a test of good Sanskrit.
- Malformed JSON: one retry, then an error.

**Scoring [Fact]:** WER, CER and T-WER, pooled over the test set (total errors / total reference length).
- Normalisation of both texts: Unicode NFKD, nukta removed, NFC, lowercase, Devanagari digits to 0–9, apostrophes and zero-width characters removed, words split where the script changes, other punctuation removed.
- T-WER uses the authors' mapping. **Difference to state:** they convert only the hypothesis; we convert the reference too, because the regular test references use both scripts.
- Words output where the reference is empty count as errors; the authors' script skips those utterances and keeps punctuation. For comparison with published numbers, run their `compute_wer.py`.
- 95% confidence intervals: bootstrap over whole recordings (2,000 resamples, seed 13), because sentences from one recording are not independent.
- Decoding for all speech models: Hindi language token, temperature fallback (0.0 to 1.0) with compression-ratio 1.35, log-probability -1.0 and no-speech 0.6 thresholds, fixed seed. Clips over 30 s are split and their text joined.
- Sanity check on the blind references (synthetic, not a model result): rewriting every mappable English word in Devanagari gives WER 26.70% and T-WER 0.00%; the authors' conversion rule gives 0.04%, the 20 words above.

**Fine-tuning [Fact]:** LoRA (rank 32, alpha 64) on the attention `q_proj` and `v_proj` layers of Whisper, learning rate 1e-3 with 500 warm-up steps, labels with timestamps, fp16, on the 47,622 corrected MUCS clips (68.02 h). Validation loss every 500 steps; the run saves a checkpoint and stops after 8 hours, and can be continued. After training the LoRA layers are merged into the model. Same decoding settings as the baselines.

**Deployment [Fact]:** Gradio app on a Hugging Face ZeroGPU Space (half an NVIDIA RTX Pro 6000 Blackwell lent per request; free daily GPU quota per visitor: 2 minutes without an account, 5 with a free account). Only transcription runs on the GPU; it asks for 20 s + 0.15 s per second of audio, at most 200 s, because ZeroGPU multiplies the request by 1.5 and refuses a free account's task above 300 s. The model is loaded onto the GPU at start-up.

**Planned [Plan]:** mBART baseline; bootstrap 95% confidence intervals over meetings; Sanskrit automatic checks.

## 7. Evaluation plan [Plan]

| Stage | Metrics |
|---|---|
| ASR | WER, CER, T-WER on the MUCS blind test (main), MUCS test and HinglishMeet |
| Diarization | DER on AMI and HinglishMeet |
| Minutes | **Action-item F1 (main)**: task, owner, deadline; names and numbers kept; share of supported statements; ROUGE-L, BERTScore. Three transcript sources (hand-corrected, zero-shot, fine-tuned) |
| Real use | Time to correct our minutes against writing them by hand |
| Human (Hinglish) | 1–5 faithfulness and usefulness; raters outside the team, blind to system |
| Sanskrit minutes | Back-translation + BERTScore, word-validity rate, LLM-as-judge; each check validated on deliberately broken Sanskrit |
| System | Processing time, GPU memory, free-quota use |

Test meetings are never used for training or prompt tuning; models and prompts are frozen before the single final test run.

**Action-item matching rules [Plan], fixed 23 Dec 2026 before any minutes were scored:** [action_item_matching.md](action_item_matching.md). In short:
- all three transcript conditions share one diarization, so line ids are identical and only the words differ
- two people write reference items separately from the hand-corrected transcript; their agreement is reported
- a predicted item matches a reference item if their lines are within 60 s and a judge rules they are the same commitment; matching is one-to-one
- an LLM judge, with two people checking at least 50 pairs per condition; people judge everything if kappa < 0.7
- headline: **strict F1** (task, owner and deadline all right), averaged over meetings, with a bootstrap over meetings; each condition run 3 times
- scored on English minutes

## 7b. Results

**Ready-made speech models on the full MUCS Hindi-English blind test [Result]** (20 Dec 2026; 4,034 clips, 35 recordings, 6.24 h; code a48b9eb, transformers 5.20.2, one Tesla T4; raw scores in `results/baselines_mucs_blind.json`). Brackets: 95% bootstrap interval over recordings.

| Model | WER % | CER % | T-WER % | Minutes |
|---|---|---|---|---|
| Whisper-small | 86.5 [79.3, 95.2] | 71.6 [64.7, 80.1] | 83.6 [76.2, 92.5] | 143 |
| IndicWhisper Hindi (medium) | 67.8 [61.9, 74.3] | 62.6 [58.2, 67.4] | 53.2 [46.4, 60.4] | 66 |
| Whisper-large-v3 | **31.8** [29.3, 34.4] | **26.0** [23.6, 28.6] | **24.3** [22.1, 26.8] | 67 |

- T-WER difference to large-v3, paired over recordings: Whisper-small +53.0 to +66.7 points, IndicWhisper +22.3 to +35.7.

**Fine-tuned models on the full MUCS blind test [Result]** (21 Dec 2026; same 4,034 clips, decoding settings and scoring as the table above; code 00f3aa6; model from Section 7b's full fine-tuning, chosen before the blind test was run; raw scores in `results/finetune_small_mucs_blind.json` and `results/finetune_turbo_mucs_blind.json`; turbo run 22 Dec, code 629d153).

| Model | WER % | CER % | T-WER % | Minutes |
|---|---|---|---|---|
| Whisper-small, ready-made | 86.5 [79.3, 95.2] | 71.6 [64.7, 80.1] | 83.6 [76.2, 92.5] | 143 |
| Whisper-large-v3, ready-made | 31.8 [29.3, 34.4] | 26.0 [23.6, 28.6] | 24.3 [22.1, 26.8] | 67 |
| Whisper-small, fine-tuned (68 h, 3 epochs) | 23.7 [20.7, 27.1] | 18.7 [15.8, 21.9] | 21.0 [18.1, 24.3] | 16 |
| **whisper-large-v3-turbo, fine-tuned (68 h, 1 epoch)** | **21.1** [18.3, 24.3] | **16.2** [13.5, 19.4] | **18.8** [16.0, 22.0] | 30 |

- Fine-tuning cut Whisper-small's T-WER from 83.6% to 21.0% (a 75% relative reduction).
- Fine-tuned small minus large-v3, paired over recordings (2,000 resamples, seed 13): **-3.4 T-WER points [-5.1, -1.6]**; better on 29 of 35 recordings.
- Without the 177 clips whose sentence also occurs in training (3,857 clips, all 35 recordings): 21.3% vs 24.4%, difference -3.1 [-4.8, -1.3], better on 27 of 35. Repeated sentences do not explain the gain.
- Fine-tuned small is about 4 times faster than large-v3 on a T4 (16 vs 67 minutes) and uses 3.3 GB. One clip has no output; one has far too much text (ready-made small: 119 and 138).
- Gap to validation (10.0%): the blind recordings are less like the training tutorials; the blind test stays the paper's figure.
- **Fine-tuned turbo is the best model.** Paired T-WER differences over recordings: vs large-v3 **-5.6 points [-7.0, -4.0]**, better on 32 of 35 recordings; vs fine-tuned small **-2.2 [-2.8, -1.5]**, better on 30 of 35. Relative to large-v3: 23% fewer T-WER errors.
- Without the 177 repeated sentences: turbo 19.1%, vs large-v3 -5.3 [-6.7, -3.7], vs fine-tuned small -2.2 [-2.8, -1.5].
- On validation the two fine-tuned models were level (10.0 vs 9.7); only the blind test separates them. Turbo: no empty outputs, one far too long; 3.9 GB, 30 minutes for the 6.24 h test on a T4.
- Whisper-small: 138 clips with far too much text cause 20% of its T-WER errors; 119 clips have no output; 49 contain a third script.
- IndicWhisper writes 15% more words than the reference, often fluent sentences that were not said. Checked on 200 clips that this is not our decoding: T-WER 47.9 (as in the full test), 45.1 (no timestamps), 46.2 (no timestamps, plain greedy).
- Removing timestamps does not help the others on the same 200 clips: small 71.0 to 80.0, large-v3 21.1 to 21.9.
- **Not directly comparable with the published MUCS numbers** (different normalisation). Run the authors' scorer on the saved transcripts before comparing.

**Fine-tuning trial, one hour of data [Observation, not a final result]** (20 Dec 2026): Whisper-small, LoRA rank 32 on `q_proj` and `v_proj`, learning rate 1e-3, 3 epochs, batch 16, 714 corrected clips (1.0 h). Scored on 200 clips spread over the validation recordings; the blind test was not used.

| Whisper-small | WER % | CER % | T-WER % |
|---|---|---|---|
| Before | 80.4 [60.0, 119.2] | 57.6 | 78.8 [58.3, 118.1] |
| After | 28.4 [24.5, 32.6] | 18.4 | 25.5 [22.2, 29.3] |

- Not explained by repeated sentences: 9 of the 200 also occur in the training hour; without them T-WER goes from 79.5 to 25.2.
- 53 of the 200 occur somewhere in the full training set, so **after full training, also report validation without repeated sentences**. In the blind test, 180 of 4,034 occur in the full training set, and no recordings are shared.
- **whisper-large-v3-turbo**, same hour of data and same 200 clips (batch 8 with 2 accumulation steps, gradient checkpointing): WER 35.0 [29.7, 42.1] to **22.3** [18.9, 25.6], CER 27.4 to 15.8, T-WER 29.4 [24.4, 35.9] to **18.9** [16.0, 21.7].
- Speed on one T4, per hour of audio per epoch: small 1.5 minutes (13.3 GB), turbo 8.0 minutes (6.8 GB, with checkpointing).

**Whisper-small, full fine-tuning [Result on validation; blind test still to do]** (21 Dec 2026): all 47,622 corrected clips (68.02 h), 3 epochs (8,931 steps), batch 8 with 2 accumulation steps, 250.5 minutes on one T4 (1.23 minutes per audio-hour per epoch, 8.5 GB). Same 200 validation clips (26 recordings) as the trials; the blind test was not used. Details in `results/finetune_small_validation.json`.

| Whisper-small on 200 validation clips | WER % | CER % | T-WER % |
|---|---|---|---|
| Ready-made (from the trial) | 80.4 [60.0, 119.2] | 57.6 | 78.8 [58.3, 118.1] |
| After 1 h of data | 28.4 [24.4, 32.4] | 18.4 | 25.5 [21.9, 29.1] |
| **After 68 h, 3 epochs** | **11.4** [9.3, 13.5] | **7.9** [6.2, 9.7] | **10.0** [7.9, 12.0] |
| Same, only the 149 clips whose sentence never occurs in training (24 recordings) | 12.4 [10.0, 14.7] | 8.9 [7.1, 10.8] | 10.7 [8.4, 13.2] |

- Repeated sentences explain little: on the 149 unseen-sentence clips, T-WER is 10.7 (all 200: 10.0). For the trials on the same 149 clips: small 24.2, turbo 18.1.
- Validation loss fell at every check after step 2,000 and was still falling at the end (0.318 at step 500, 0.193 at 4,000, 0.128 at 8,931), so more data or epochs may still help.
- **whisper-large-v3-turbo, full fine-tuning** (22 Dec 2026): same data and settings, but **1 epoch** (2,977 steps; 3 epochs would need about 27 GPU hours) and validation loss every 1,000 steps; 529 minutes on one T4 (7.78 minutes per audio-hour per epoch, 7.4 GB). Same 200 validation clips: WER 12.0 [9.9, 14.5], CER 8.6, **T-WER 9.7 [8.0, 11.5]**; on the 149 unseen-sentence clips 12.8 / 9.7 / 10.0. Validation loss 0.213, 0.166, 0.127 at steps 1,000, 2,000, 2,977: still falling. Details in `results/finetune_turbo_validation.json`.
- Fully trained small (10.0) beats the turbo one-hour trial (18.9) on validation. Validation recordings are tutorials like the training data, so this is in-domain; **the blind test is the figure for the paper**.

**Speaker diarization on the AMI test set [Result]** (23 Dec 2026; pyannote community-1 via pyannote.audio 4.2.0; 16 meetings, 9.06 h, Mix-Headset audio from the Hugging Face copy `diarizers-community/ami`, matched by file name; official "only words" references and scoring regions of the pyannote AMI setup; DER with no collar, overlapping speech scored; 95% bootstrap interval over meetings, 2,000 resamples, seed 13; raw numbers in `results/der_ami_community1.json`).

| Output | DER % | Missed % | False alarm % | Confusion % |
|---|---|---|---|---|
| Full (overlaps allowed) | **17.0** [14.9, 19.0] | 9.5 | 3.6 | 3.9 |
| Exclusive (one speaker at a time; used by the app) | **22.3** [18.4, 25.7] | 17.4 | 2.3 | 2.5 |

- The full DER equals pyannote's own report for this setup (17.0), so the setup is reproduced.
- Exclusive output cannot cover overlapping speech, so missed speech roughly doubles while confusion falls.
- Number of speakers right in 12 of 16 meetings (5 found instead of 4 in the other 4). The EN2002 meetings, with the most overlap, are hardest (full 17.5–23.2, exclusive 27.4–33.9).
- 26.1 GPU minutes for 9.06 h on one T4 (173 s per audio hour).
- AMI is English; Hinglish DER needs the HinglishMeet development meetings.

## 8. Observations so far (not results)

All from one 2.3-minute English meeting clip (from YouTube, ending in music) unless stated. n = 1; use only as anecdotes or motivation.

| # | What we saw | Possible use in paper |
|---|---|---|
| O1 | Chunked Whisper-small: 25 repeated "Thank you very much" segments over closing music. Long-form decoding with safeguards: 0 repeats, sentence-level timestamps, a missed final sentence recovered, "Grid. Uh" corrected to "Good". | Motivates decoding choice; hallucination over non-speech |
| O2 | Processing time on an 8-core laptop CPU: about 3 min (chunked) vs 96 s (long-form) including the LLM call. Cause not isolated; the repetition loop may account for part. | System section; motivates GPU deployment |
| O3 | Groq gpt-oss-120b, Sanskrit minutes, ~1,550 prompt tokens: default reasoning used 1,153 of 1,655 output tokens on reasoning; low effort used 149 of 385. A default-effort run once failed by hitting the output limit. | Practical note on reasoning models for non-Latin output |
| O4 | Sanskrit minutes requested 6 times with the same transcript: Devanagari output 6/6. Technical terms (UI, authentication) stayed in English; occasional Hindi word ("पहले"). | RQ3 qualitative example |
| O5 | Greeting-only clip: lists correctly empty, but summary invented a sentence about the agenda. | Faithfulness motivation (RQ2) |
| O6 | Whisper-small on 16 blind test clips: plain greedy decoding fell into repetition loops, WER 196%; with safeguards 86%. One clip still produced text in Lao script. Far too few clips for a result. | Justifies decoding settings |
| O7 | Deployed Space, one 10.0-minute MUCS blind-test recording: transcription 78.4 s on the GPU (about 0.13 s per second of audio), 101–111 s end to end including Groq minutes. n = 1; repeat on meetings. | Sets the GPU time request and the length limits |
| O8 | AMI IS1009a, first 300 s, the app's speaker-then-clip path (fine-tuned Whisper, Hindi mode): 4 speakers, introductions attributed to the right people; clips under about 0.5 s (one of 0 s) became invented Devanagari text; short English backchannels sometimes written as Devanagari filler; 168 s on a T4 (0.56 s per audio second), about 7 times slower than the batched blind-test scoring. n = 1. | Motivates a minimum clip length and faster batching |
| O9 | Same 300 s after two changes (clips under 0.5 s dropped; clips decoded in batches of 16 with the blind-test code): 58 turns to 32 clips, 4 speakers, 34.1 s on a T4 (0.114 s per audio second: diarization 13.4 s, transcription 19.6 s), 5 times faster than O8; the 0-s junk clip is gone. In Hindi mode, unclear English speech still comes out as Devanagari filler (e.g. "क्षण कंट्रेप्शव"), expected for an English meeting. n = 1. | Speed and quality of the app path; English-only meetings may need language detection |
| O10 | Deployed Space with speakers, AMI IS1009a 50–170 s (4 speakers): 14 segments, all 4 speakers, introductions on the right people; minutes name Betsy as project manager; 9.1 s on the ZeroGPU GPU for 120 s (0.076 s per audio second, diarization included; asked for 38 s), 23 s end to end. n = 1. | The speaker path fits the free GPU quota |
| O11 | Split-and-merge minutes on the AMI IS1009a 300-s transcript (44 lines, 8.5 k characters), pieces forced to 3,000 characters (2 pieces + 1 merge call), Groq gpt-oss-120b, 10 runs over four languages and three prompt versions: every action item cited a real line. With only the summary checked for script, Hindi and Sanskrit minutes kept English decisions and tasks copied from the English pieces; after the per-field check and a translate instruction, all four languages were in the right script. The number of action items varied from 1 to 6 between runs. 3.3–27 s per meeting (the slow runs probably waited on rate limits; not checked). n = 1 meeting, English speech. | Motivates per-field script checks and repeated runs in the error study |
| O12 | English check, 30-minute real meeting (GitLab Product Marketing weekly, YouTube lBVtvOpU80Q, first 1,790 s), app's speaker path on a Kaggle T4 (notebook 12): 7 speakers, 197 segments, 22.2 k characters; 298 s (0.166 s per audio second: diarization 86 s, transcription 211 s); Hindi mode on English speech: 2.3% of letters Devanagari (short junk such as "इस", "अब"); word disagreement with YouTube's own automatic captions 16.1% (760 / 4,732 words); both are machine output, so this is not a WER; minutes (3 pieces + 1 merge, 28–93 s): every action item cites real lines; owners and the one deadline ("Tuesday") plausible on reading; English 8 items, other languages 9–11; **Sanskrit minutes were Hindi** (Hindi verbs throughout) and **Hinglish decisions and tasks stayed English**; open questions quoted line numbers. n = 1 meeting, English, read by one person, no reference minutes. | Long-meeting path works; Sanskrit needs a Sanskrit-vs-Hindi check (RQ3); no Roman Hinglish check |
| O13 | Sanskrit-not-Hindi fix, Groq gpt-oss-120b, 23 Dec 2026: on the O12 30-minute transcript, 6 runs: 5 real Sanskrit (Hindi-word share 0.000–0.005, against 0.336 before the fix), 1 failed as unreadable JSON (not reproduced); on the 5-minute AMI transcript, 4 runs, all Sanskrit (share 0.000), action items 0, 2, 3, 3. Hindi minutes unaffected (share 0.332). n = 2 meetings; Sanskrit quality not judged. | Guard against Hindi drift; RQ3 still needs a real Sanskrit check |

## 9. Limitations to state

- HinglishMeet is small (2 hours), so only large differences will be detectable; it is sourced from YouTube, not private meetings; not released as audio.
- MUCS is lecture speech, not meetings.
- **Release [Fact]:** the fine-tuned turbo is public under CC BY-SA 4.0, because the training data is CC BY-SA 4.0 and the law on trained weights is unsettled; state this in the paper.
- The fine-tuned models had different budgets (small 3 epochs, turbo 1 epoch, set by the free GPU quota); their comparison is of what was affordable, not of equal training.
- Validation scores of the fine-tuned models are on 200 clips from 26 recordings of the same kind as the training data; they are in-domain and only guide choices.
- The regular MUCS test shares 33.9% of its sentences with training, so fine-tuned scores on it are optimistic; the blind test is the main figure.
- T-WER only forgives words in the mapping file.
- Sanskrit minutes are evaluated automatically, without human raters.
- Free-tier services (Groq, ZeroGPU) have quotas and may change during the project.
- Reference-paper comparisons are indirect: different test data.

## 10. References (to complete)

1. Radford et al., Robust Speech Recognition via Large-Scale Weak Supervision (Whisper).
2. Bhogale et al., Vistaar: Diverse Benchmarks and Training Sets for Indian Language ASR, Interspeech 2023. https://github.com/AI4Bharat/vistaar
3. Diwan et al., MUCS 2021, Interspeech 2021, DOI 10.21437/Interspeech.2021-1339. https://www.openslr.org/104 (data, T-WER definition, mapping file)
4. Mehnaz et al., GupShup, EMNLP 2021. https://aclanthology.org/2021.emnlp-main.499
5. Adiga et al., Automatic Speech Recognition in Sanskrit: A New Speech Corpus and Modelling Insights, Findings of ACL 2021.
6. IndicVoices, Findings of ACL 2024. https://huggingface.co/datasets/ai4bharat/IndicVoices
7. Zhong et al., QMSum, 2021. Hu et al., MeetingBank, 2023 (arXiv 2305.17529).
8. Gopi Krishna & Thilagam, IEEE AIC 2026, DOI 10.1109/AIC70896.2026.198.
9. Shetty et al., SCRS 2026, DOI 10.56155/978-81-975670-2-5-5.
10. Emond et al., Transliteration Based Approaches to Improve Code-Switched Speech Recognition Performance, SLT 2018 (toWER).
11. Baroudi et al., DASHA, arXiv 2603.06373.
12. Cornell et al., CHiME-7/8 review, arXiv 2507.18161.
13. Binici et al., MEDSAGE, arXiv 2408.14418.
14. Kirstein et al., What's under the hood, arXiv 2404.11124.
15. Porada et al., OSynth, arXiv 2610.29319.
16. Havare et al., Lost in Transcription, arXiv 2601.15339.
17. CS-Sum, arXiv 2505.13559.
18. Sadhukhan & Punyeshwarananda, Sanskrit ASR with transfer learning, arXiv 2501.10024.
19. Hu et al., LoRA: Low-Rank Adaptation of Large Language Models, ICLR 2022.
20. Creative Commons, Using CC-licensed works for AI training (guidance). Szkalej & Senftleben, Share Alike and ML, JIPITEC 2024.
21. Our model: https://huggingface.co/Vipranshkaushik/whisper-large-v3-turbo-hinglish (CC BY-SA 4.0).

## Update log

| Date | Phase | Added |
|---|---|---|
| 15 Dec 2026 | 0–1 | Sections 1–10 created; method as implemented; observations O1–O5 |
| 19 Dec 2026 | 2 (part) | MUCS licence, test-split statistics, script inconsistency table, cleaning rules |
| 19 Dec 2026 | 3 (part) | T-WER credited to Diwan et al. and removed from our contributions; blind test statistics and published baselines; scoring method |
| 19 Dec 2026 | Planning | Main question, hypothesis and main metric; first literature search (DASHA, CHiME review, Sanskrit Whisper); HinglishMeet size |
| 20 Dec 2026 | 2–3 | Full MUCS counts and overlap; decoding settings and confidence intervals; observation O6 |
| 20 Dec 2026 | 3 | **First results:** ready-made models on the blind test; listening check; timing correction method |
| 20 Dec 2026 | 3 | Timing correction run on all training audio; agreement with the listening check; corrected training set |
| 20 Dec 2026 | 3 | Second listening check (26% to 10% bad clips); final cut-off and training set size |
| 20 Dec 2026 | 3 | One-hour fine-tuning trials of Whisper-small and whisper-large-v3-turbo; repeated-sentence check |
| 21 Dec 2026 | 3 | Fine-tuning method; Whisper-small fully trained: validation T-WER 10.0% (10.7% on unseen sentences) |
| 21 Dec 2026 | 3 | **Fine-tuned Whisper-small on the blind test: T-WER 21.0%, 3.4 points better than large-v3 (paired [-5.1, -1.6])** |
| 22 Dec 2026 | 3 | Turbo fully trained (1 epoch); **fine-tuned turbo on the blind test: T-WER 18.8%, 5.6 points better than large-v3 and 2.2 better than fine-tuned small** |
| 23 Dec 2026 | 3 | Model release (Hugging Face, CC BY-SA 4.0); references for LoRA and the licence question; the app now uses the fine-tuned turbo |
| 23 Dec 2026 | 5 (early) | Deployment on ZeroGPU; observation O7 (GPU time per audio minute) |
| 23 Dec 2026 | 4 | Speaker pipeline (diarize, then transcribe turns as clips) and why; **DER on AMI test: 17.0% full, 22.3% exclusive**; observations O8–O10 (speakers on the deployed Space) |
| 23 Dec 2026 | 4 (early) | Minutes method for long transcripts (split, English pieces, merge), action-item grounding, per-field script check; action-item matching rules fixed before results; observation O11 |
| 23 Dec 2026 | 4 (early) | Observation O12 (30-minute English meeting: speed on a T4, minutes in four languages, Sanskrit drifting into Hindi); ZeroGPU duration factor in the deployment method |
| 23 Dec 2026 | 4 (early) | Sanskrit-not-Hindi rule and check in the minutes method; observation O13 |
