# Bilingual Hinglish Meeting Transcriber and Minutes Generator

**Using Speech Recognition and Large Language Models** — Final-year project

A web app that takes a meeting recording where people switch between Hindi and English (Hinglish) and produces:

- a **transcript** with speaker labels and timestamps, editable in the browser
- **meeting minutes**: summary, decisions, action items (owner + deadline) and open questions
- output in **English, Roman-script Hinglish, Devanagari Hindi, or Sanskrit (beta, minutes only)**

The project also includes an exploratory research track on **Sanskrit**. Sanskrit is not used in everyday meetings, so we treat it as a **low-resource test case**: it is close to Hindi but has little speech data. We test speech recognition on spoken Sanskrit (lectures, talks, radio) and offer Sanskrit as an output language for the minutes.

> **Status:** Planning. The scope and the dataset list are drafts for review by the team and our mentor.

## Planning documents

| Document | Contents |
|---|---|
| [Project_Scope.pdf](Project_Scope.pdf) | Problem, what we build, pipeline, research questions, contributions, Sanskrit track, evaluation, free deployment plan, timeline and roles |
| [Datasets.pdf](Datasets.pdf) | Candidate datasets with size, how we use each one, access and licence, and links |

## Planned pipeline

```
Audio → noise reduction + voice activity detection
      → speaker diarization (pyannote 3.1)
      → speech recognition (Whisper-small fine-tuned on Hinglish, int8 on CPU)
      → script normalisation (Devanagari ↔ Roman)
      → LLM minutes generation (structured JSON)
      → web interface
```

## Research questions

1. **RQ1:** How much does fine-tuning Whisper on code-switched speech reduce errors on Hinglish meetings, compared with zero-shot Whisper large-v3 and IndicWhisper?
2. **RQ2:** Do LLMs write better Hinglish minutes than a fine-tuned seq2seq baseline (mBART on GupShup), and how much do transcription errors degrade those minutes?
3. **RQ3 (Sanskrit, exploratory):** Sanskrit is not a meeting language, so we use it as a low-resource test case. How well do Hindi-trained speech models handle spoken Sanskrit, and can LLMs write usable Sanskrit minutes of Hinglish meetings?

## Main datasets

- **Hinglish / Hindi speech:** MUCS 2021 Hindi-English (OpenSLR 104), MUCS 2021 Hindi (OpenSLR 103), Vistaar, IndicVoices
- **Meetings and summarization:** GupShup, AMI Meeting Corpus, QMSum, MeetingBank
- **Sanskrit:** Vāksañcayaḥ (main training and test set), Kathbath (second test set with different speakers)
- **Our own:** *HinglishMeet*, a test set of 20–30 consented mock meetings (about 8 hours) that we will record, with hand-written transcripts and reference minutes

[Datasets.pdf](Datasets.pdf) has the full list with links.

## Evaluation

| Stage | Metrics |
|---|---|
| Speech recognition | WER, CER, mixed error rate (script-normalised) |
| Diarization | DER |
| Minutes | ROUGE-L, BERTScore, action-item F1 |
| Human | 1–5 rating for faithfulness and usefulness |
| Sanskrit minutes | Automatic: back-translation + BERTScore (meaning), word-validity rate from a Sanskrit analyser (grammar), LLM-as-judge (fluency) |
| System | Speed on free CPU (real-time factor), RAM usage |

## Planned stack (free services only)

| Part | Service |
|---|---|
| Frontend | React (Vite) on Vercel or GitHub Pages |
| Backend + models | FastAPI in Docker on Hugging Face Spaces (free CPU) |
| LLM | Free API tier (Groq or Gemini), small local model as fallback |
| Data + login | Supabase free tier |
| Training | Kaggle and Colab free GPUs; model weights on Hugging Face Hub |

## Timeline (Dec 2026 – May 2027)

| Months | Work |
|---|---|
| Dec–Jan | Literature review, dataset access, record HinglishMeet |
| Jan–Feb | Speech recognition baselines, Whisper LoRA fine-tuning on MUCS |
| Feb–Mar | Diarization and LLM minutes, app v1 |
| Mar | Sanskrit experiments, app v2 |
| Apr | Full evaluation, human study, deployment |
| May | Paper submission, final demo |
