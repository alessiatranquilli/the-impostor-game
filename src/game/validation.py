"""Rule-based validation for speaking turns."""

import re
from dataclasses import dataclass
from functools import cache, lru_cache

import wn
from wn.morphy import Morphy

from .state import PublicWord

SINGLE_WORD_PATTERN = re.compile(r"[^\W\d_]+(?:['’][^\W\d_]+)*")


@dataclass(frozen=True)
class WordRejection:
    reason: str
    matched_word: str | None = None


@cache
def _compound_dictionary() -> wn.Wordnet:
    return wn.Wordnet("oewn:2025", search_all_forms=False)


@cache
def _lexical_dictionary() -> wn.Wordnet:
    return wn.Wordnet("oewn:2025", lemmatizer=Morphy())


@lru_cache(maxsize=4096)
def _lemma_keys(word: str) -> frozenset[tuple[str, str]]:
    return frozenset((entry.lemma(), entry.pos) for entry in _lexical_dictionary().words(word))


@lru_cache(maxsize=4096)
def _synset_keys(word: str) -> frozenset[tuple[str, str]]:
    return frozenset((synset.id, synset.pos) for synset in _lexical_dictionary().synsets(word))


def _share_synset(
    first: frozenset[tuple[str, str]], second: frozenset[tuple[str, str]]
) -> bool:
    shared = first & second
    if not shared:
        return False
    if any(pos == "n" for _, pos in first) and any(pos == "n" for _, pos in second):
        return any(pos == "n" for _, pos in shared)
    return True


def validate_word(
    word: str,
    secret_word: str,
    public_history: list[PublicWord],
    *,
    is_impostor: bool,
) -> WordRejection | None:
    """Return the rejection reason and any matching word."""
    candidate_word = word.strip()
    is_compound = " " in candidate_word or "-" in candidate_word
    if not is_compound and not SINGLE_WORD_PATTERN.fullmatch(candidate_word):
        return WordRejection("invalid_format")

    candidate_key = candidate_word.casefold()
    secret_key = secret_word.strip().casefold() if not is_impostor else None
    if candidate_key == secret_key:
        return WordRejection("secret_word", secret_word)

    history = [(entry.word, entry.word.strip().casefold()) for entry in public_history]
    for previous_word, previous_key in history:
        if candidate_key == previous_key:
            return WordRejection("repeated_word", previous_word)

    if is_compound:
        entries = _compound_dictionary().words(candidate_word)
        if not any(entry.lemma().casefold() == candidate_key for entry in entries):
            return WordRejection("invalid_compound")

    candidate_lemmas = _lemma_keys(candidate_key)
    if secret_key is not None and candidate_lemmas & _lemma_keys(secret_key):
        return WordRejection("secret_word_inflection", secret_word)
    for previous_word, previous_key in history:
        if candidate_lemmas & _lemma_keys(previous_key):
            return WordRejection("repeated_lemma", previous_word)

    candidate_synsets = _synset_keys(candidate_key)
    if secret_key is not None and _share_synset(candidate_synsets, _synset_keys(secret_key)):
        return WordRejection("secret_word_synonym", secret_word)
    for previous_word, previous_key in history:
        if _share_synset(candidate_synsets, _synset_keys(previous_key)):
            return WordRejection("repeated_synonym", previous_word)
    return None
