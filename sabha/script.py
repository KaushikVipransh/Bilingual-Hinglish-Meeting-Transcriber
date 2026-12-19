"""Text clean-up shared by scoring and display of mixed Devanagari/Roman text."""

import re
import unicodedata

DEVANAGARI = "\u0900-\u097f"
NUKTA = "\u093c"
DIGITS = {ord("\u0966") + i: str(i) for i in range(10)}  # Devanagari digits to 0-9

_BOUNDARY = re.compile(f"(?<=[{DEVANAGARI}])(?=[A-Za-z])|(?<=[A-Za-z])(?=[{DEVANAGARI}])")
_DROP = re.compile("['\u2019\u200b-\u200d\ufeff]")  # apostrophes and invisible characters


def normalize_text(text: str) -> str:
    """Lowercase, drop punctuation and spelling variants that carry no meaning.

    Splits words run together across scripts ("दायाँclick" becomes "दायाँ click").
    """
    text = unicodedata.normalize("NFKD", text).replace(NUKTA, "")
    text = unicodedata.normalize("NFC", text).lower().translate(DIGITS)
    text = _BOUNDARY.sub(" ", _DROP.sub("", text))
    # Keep letters, vowel signs (Unicode marks) and numbers; everything else is a separator.
    return " ".join("".join(c if unicodedata.category(c)[0] in "LMN" else " " for c in text).split())
