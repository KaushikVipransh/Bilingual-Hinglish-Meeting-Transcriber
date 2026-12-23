# Action-item matching rules (RQ2)

**Written 23 Dec 2026, before any minutes were scored.** These rules fix how action-item F1 and the other minutes scores are computed for the error study. Any change after scoring starts must be listed under "Changes" at the end, with the date and the reason, and reported in the paper as a deviation.

## 1. What is compared

The error study compares minutes written from three transcripts of the same meeting:

- (a) **hand-corrected**: the reference transcript
- (b) **ready-made**: whisper-large-v3
- (c) **fine-tuned**: our whisper-large-v3-turbo

All three use **the same speaker turns and clips**: diarize the meeting once, then transcribe the same clips with each model; the hand-corrected transcript is the corrected text of those clips. The line ids (`segment_ids`) and times are then identical across conditions, and only the words differ. This isolates speech recognition errors from diarization errors.

Prompts, model (`openai/gpt-oss-120b`), temperature (0.2) and code are frozen on 7 Mar 2027 before the test meetings are run. The HinglishMeet test meetings are never used to tune prompts.

## 2. Reference action items

- Two team members, working separately, read the **hand-corrected transcript** (not any minutes) and list each action item: a task someone agreed or was asked to do after the meeting. For each, they note:
  - the task
  - the owner (a name or speaker label, or "not stated")
  - the deadline (as said, or "not stated")
  - the line ids where it was said
- They then compare lists and settle disagreements by discussion. Agreement before discussion is reported as F1 between the two lists, matched with the rules below.
- A task said more than once is one item, listing all its lines.
- Suggestions nobody took up, past actions ("I sent it yesterday") and questions are not action items.

## 3. Matching a predicted item to a reference item

A predicted item P and a reference item R are a **candidate pair** if:

1. any line P cites starts within **60 seconds** of any line R lists; and
2. a judge decides P and R describe **the same commitment**: the same action on the same thing, in any wording or language. Owner and deadline are not considered for this decision.

Further rules:

- Matching is **one-to-one**. Among candidate pairs, choose the assignment with the most matches; break ties by the smallest time gap.
- A predicted item that joins two reference items matches only one of them; the other reference item counts as missed.
- A reference item split into two predicted items matches one of them; the other counts as a false positive.
- A predicted item with no valid line id is already removed by the app (`parse_minutes`), so it cannot match.

**Judge:** an LLM judge (a different prompt from the minutes prompt, temperature 0) proposes the "same commitment" decisions. Two people check a random sample of **at least 50 pairs**, or all pairs if there are fewer, from every condition, blind to the condition. If their agreement with the judge (Cohen's kappa) is below 0.7, people judge all pairs instead.

## 4. Scores

For each meeting and condition:

- **Task precision** = matched / predicted items; **task recall** = matched / reference items; **task F1** = their harmonic mean. If a meeting has no reference items and no predicted items, it is skipped for F1 and reported separately.
- **Owner accuracy** (among matched items):
  - correct if the owner is the same person: the same name, or a speaker label that is that person in the reference transcript
  - "not stated" is correct only if the reference also says "not stated"
- **Deadline accuracy** (among matched items):
  - correct if it names the same day or time, whatever the language ("Friday" = "शुक्रवार" = "shukravar")
  - a vaguer deadline counts as wrong ("next week" for "Monday")
  - "not stated" is correct only if the reference also says "not stated"
- **Strict F1** (the headline number): as task F1, but a match counts only if the owner and deadline are also correct.

Main figure: **strict F1 averaged over meetings**, with 95% confidence intervals from a bootstrap over meetings (2,000 resamples, seed 13). Differences between conditions use a paired bootstrap over meetings.

**Runs:** the LLM gives different minutes on the same transcript (on 23 Dec, between 1 and 6 action items across 10 runs on one 5-minute meeting, in four languages and while the merge prompt was being changed). Each condition is therefore run **3 times** per meeting; the score of a meeting is the mean over the 3 runs, and the spread is reported.

**Language:** the error study is scored on **English** minutes. The other three languages are checked only for validity: correct script, and every action item citing a real line.

## 5. Other minutes scores

- **Names and numbers kept:**
  - from the hand-corrected transcript, list every person name, number, amount and date that appears in a reference action item or decision
  - score the share of them that appear in the minutes, with the same value
  - spelling variants and transliterations count ("Rohit" = "रोहित")
- **Supported statements:**
  - split each set of minutes into statements: each summary sentence, decision, action item and open question
  - a statement is supported if the hand-corrected transcript backs it
  - people judge a random sample of 100 statements per condition, blind to the condition, and report the share supported
- **ROUGE-L and BERTScore:** against minutes written from the hand-corrected transcript. Reported only to show whether they follow strict F1; they are not used as the main result.

## Changes

None yet.
