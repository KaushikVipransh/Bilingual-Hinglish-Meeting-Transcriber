---
title: Sabha
emoji: 📝
colorFrom: yellow
colorTo: red
sdk: gradio
sdk_version: 6.33.0
python_version: "3.12"
app_file: app.py
license: mit
short_description: Minutes from Hindi-English (Hinglish) meeting recordings
models:
- Vipranshkaushik/whisper-large-v3-turbo-hinglish
---

# Sabha: Hinglish meeting minutes

Upload or record a meeting where people mix Hindi and English. Sabha transcribes it with a Whisper model fine-tuned on Hinglish speech ([model card](https://huggingface.co/Vipranshkaushik/whisper-large-v3-turbo-hinglish)) and writes minutes: summary, decisions, action items and open questions, in English, Hinglish, Hindi or Sanskrit (beta).

- Recordings up to 30 minutes. Transcription uses a shared free GPU with a daily limit per visitor; signing in to Hugging Face gives a larger limit.
- The transcript text is sent to Groq to write the minutes. Audio is not stored.
- Everyone is shown as one speaker for now.
- Student research project; check the minutes before relying on them. Code: <https://github.com/KaushikVipransh/Bilingual-Hinglish-Meeting-Transcriber>
