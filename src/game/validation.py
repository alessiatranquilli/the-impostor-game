"""Rule-based validation for speaking turns."""

import re
from functools import cache
import wn
from .state import PublicWord

SINGLE_WORD_PATTERN = re.compile(r"[^\W\d_]+(?:['’][^\W\d_]+)*")

@cache
def _compound_dictionary() -> wn.Wordnet:
    return wn.Wordnet("oewn:2025", search_all_forms=False)


def validate_word(
    word: str,
    secret_word: str,
    public_history: list[PublicWord],
    *,
    is_impostor: bool,
) -> str | None:
    """Return a rejection reason, or None if the rule-based checks pass."""
    candidate_word = word.strip()
    is_compound = " " in candidate_word or "-" in candidate_word
    if not is_compound and not SINGLE_WORD_PATTERN.fullmatch(candidate_word):
        return "invalid_format"

    if not is_impostor and candidate_word.casefold() == secret_word.strip().casefold():
        return "secret_word"
    
    for entry in public_history:
        previous_word = entry.word.strip().casefold()
        if candidate_word.casefold() == previous_word:
            return "repeated_word"

    if is_compound:
        entries = _compound_dictionary().words(candidate_word)
        if not any(entry.lemma().casefold() == candidate_word.casefold() for entry in entries):
            return "invalid_compound"
    return None
