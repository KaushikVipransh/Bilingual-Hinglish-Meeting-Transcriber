# Bilingual Hinglish Meeting Transcriber and Minutes Generator

**Using Speech Recognition and Large Language Models** — Final-year project

A web app that takes a meeting recording where people switch between Hindi and English (Hinglish) and produces:

- a **transcript** with speaker labels and timestamps, editable in the browser
- **meeting minutes**: summary, decisions, action items (owner + deadline) and open questions
- output in **English, Roman-script Hinglish, Devanagari Hindi, or Sanskrit (beta, minutes only)**

The project also includes an exploratory research track on **Sanskrit**. Sanskrit is not used in everyday meetings, so we treat it as a **low-resource test case**: it is close to Hindi but has little speech data. We test speech recognition on spoken Sanskrit (lectures, talks, radio) and offer Sanskrit as an output language for the minutes.

> **Try it:** <https://huggingface.co/spaces/Vipranshkaushik/sabha> (free GPU with a daily limit per visitor).
>
> **Status:** a recording goes in, a transcript and minutes come out. Speech recognition uses our [Whisper-large-v3-turbo fine-tuned on Hinglish](https://huggingface.co/Vipranshkaushik/whisper-large-v3-turbo-hinglish) (T-WER 18.8% on the MUCS 2021 blind test, against 24.3% for ready-made Whisper-large-v3). Speaker labels come in a later phase.

## Run it locally

Needs Python 3.10+. Keep the virtual environment **outside** OneDrive so the large model libraries don't sync.

```bash
python -m venv ~/.venvs/sabha
# Windows: ~/.venvs/sabha/Scripts/activate    macOS/Linux: source ~/.venvs/sabha/bin/activate
pip install -e ".[asr,app,dev]"
```

The minutes step needs a free Groq API key. Set it as an environment variable; never put it in code or commit it.

```powershell
# Windows PowerShell (applies to new terminals)
setx GROQ_API_KEY "your-key-here"
```

Then:

```bash
python app.py          # opens http://127.0.0.1:7860
pytest                 # fast tests (no downloads, no key needed)
pytest --runslow       # also runs the real Whisper models (downloads about 2.6 GB once)
```

The app downloads the fine-tuned model (1.6 GB) on first use. On a laptop CPU it is slow (several times real time); the deployed app will use a GPU. For quick local runs use the smaller, less accurate Whisper-small:

```bash
SABHA_ASR_MODEL=openai/whisper-small python app.py   # PowerShell: $env:SABHA_ASR_MODEL="openai/whisper-small"; python app.py
```

`SABHA_ASR_LANGUAGE` sets the decoding language (default `hi`, as the model was trained; `auto` lets Whisper detect it).

## Planning documents

| Document | Contents |
|---|---|
| [Project_Scope.pdf](Project_Scope.pdf) | Problem, what we build, pipeline, research questions, contributions, Sanskrit track, evaluation, free deployment plan, timeline and roles |
| [docs/Implementation_Plan.md](docs/Implementation_Plan.md) | Phase-by-phase build plan with dates, owners and completion checks |
| [Datasets.pdf](Datasets.pdf) | Candidate datasets with size, how we use each one, access and licence, and links |

## System architecture

![Sabha system architecture: audio is checked, transcribed and labelled by speaker, edited, then turned into checked minutes; training on Kaggle supplies a better speech model](docs/architecture.png)

Blue parts are built, dashed parts are planned. Audio is never sent to the LLM service, only transcript text.

## Planned pipeline

```
Audio → noise reduction + voice activity detection
      → speaker diarization (pyannote 3.1)
      → speech recognition (Whisper-large-v3-turbo fine-tuned on Hinglish)
      → script normalisation (Devanagari ↔ Roman)
      → LLM minutes generation (structured JSON)
      → Gradio web app
```

## Research questions

**Main question:** When speech recognition gets Hinglish wrong, how much worse do the minutes get, and does fine-tuning fix it?

1. **RQ1:** How much does fine-tuning Whisper on code-switched speech reduce errors on Hinglish meetings, compared with zero-shot Whisper large-v3 and IndicWhisper?
2. **RQ2:** Do LLMs write better Hinglish minutes than a fine-tuned seq2seq baseline (mBART on GupShup), and how much do transcription errors degrade those minutes?
3. **RQ3 (Sanskrit, exploratory):** Sanskrit is not a meeting language, so we use it as a low-resource test case. How well do Hindi-trained speech models handle spoken Sanskrit, and can LLMs write usable Sanskrit minutes of Hinglish meetings?

## Main datasets

- **Hinglish / Hindi speech:** MUCS 2021 Hindi-English (OpenSLR 104), MUCS 2021 Hindi (OpenSLR 103), Vistaar, IndicVoices
- **Meetings and summarization:** GupShup, AMI Meeting Corpus, QMSum, MeetingBank
- **Sanskrit:** Vāksañcayaḥ (main training and test set), Kathbath (second test set with different speakers)
- **Our own:** *HinglishMeet*, a small test set: a 10-minute section from each of 12 Hinglish meetings found on YouTube, with corrected transcripts and reference minutes. We release links and annotations, not audio

[Datasets.pdf](Datasets.pdf) has the full list with links.

## Evaluation

| Stage | Metrics |
|---|---|
| Speech recognition | WER, CER, T-WER (WER that accepts an English word in either script; Diwan et al., 2021) |
| Diarization | DER |
| Minutes | **Action-item F1** (main), share of statements the transcript supports, ROUGE-L, BERTScore |
| Human | 1–5 rating for faithfulness and usefulness |
| Sanskrit minutes | Automatic: back-translation + BERTScore (meaning), word-validity rate from a Sanskrit analyser (grammar), LLM-as-judge (fluency) |
| Real use | Time to correct our minutes against writing them by hand |
| System | Processing time, failed runs, GPU memory, free-quota use |

## Planned stack (free services only)

| Part | Service |
|---|---|
| App + models | Gradio app on Hugging Face ZeroGPU (free GPU; needs an account over 30 days old) |
| LLM | Groq free tier (gpt-oss-120b); long transcripts sent in parts |
| Data | Nothing stored: audio deleted after processing, minutes downloaded by the user |
| Training | Kaggle and Colab free GPUs; model weights on Hugging Face Hub |

A React frontend and user login are stretch goals.

## Timeline (Dec 2026 – May 2027)

| Months | Work |
|---|---|
| Dec–Jan | Literature review, dataset access, collect HinglishMeet |
| Jan–Feb | Speech recognition baselines, Whisper LoRA fine-tuning on MUCS |
| Feb–Mar | Diarization and LLM minutes, app v1 |
| Mar | Sanskrit experiments, app v2 |
| Apr | Full evaluation, human study, deployment |
| May | Paper submission, final demo |
