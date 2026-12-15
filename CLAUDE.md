# Instructions for Claude sessions on this project

1. **Start by reading [docs/PROJECT_STATUS.md](docs/PROJECT_STATUS.md).** It says what is built, what was decided and why, and what comes next. Paper material is in [docs/PAPER_NOTES.md](docs/PAPER_NOTES.md).
2. **When a phase of [docs/Implementation_Plan.md](docs/Implementation_Plan.md) is completed, update both docs in the same commit:**
   - PROJECT_STATUS.md: phase table, "What works now", decisions, open decisions, known issues, next steps, changelog, "Last updated".
   - PAPER_NOTES.md: method as actually implemented, new observations or results with exact numbers and conditions, limitations, references, update log.
   - Mark every PAPER_NOTES item as [Fact], [Plan], [Observation] or [Result]. Never present an observation from a few examples as a result.
3. **Commits and pull requests must not include a Claude co-author line** or any Claude attribution.
4. Write a failing test before changing code. Run `pytest` before committing.
5. Never commit API keys, `.env`, audio, datasets or model files. The Groq key is read from the `GROQ_API_KEY` environment variable.
6. The Python environment lives outside OneDrive (for example `~/.venvs/sabha`). On the lead's Windows laptop, PyAV is blocked by Smart App Control; do not try to bypass it.
