"""Rule-based validation for speaking turns and final guesses."""

import re
from dataclasses import dataclass
from functools import cache, lru_cache
from unicodedata import category

import wn
from wn.morphy import Morphy

from .state import PublicWord

SINGLE_WORD_PATTERN = re.compile(r"[^\W\d_]+(?:['’][^\W\d_]+)*")


@dataclass(frozen=True)
class WordRejection:
    reason: str
    matched_word: str | None = None


def clean_spoken_word(word: str) -> str:
    """Strip surrounding whitespace, punctuation and symbols from a proposal."""

    def is_padding(character: str) -> bool:
        return character.isspace() or category(character)[0] in "PS"

    start = 0
    end = len(word)
    while start < end and is_padding(word[start]):
        start += 1
    while end > start and is_padding(word[end - 1]):
        end -= 1
    return word[start:end]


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
def _derivation_keys(word: str) -> frozenset[tuple[str, str]]:
    related_words = [
        related.word()
        for sense in _lexical_dictionary().senses(word)
        for related in sense.get_related("derivation")
    ]
    return frozenset((entry.lemma(), entry.pos) for entry in related_words)


def _is_direct_derivation(first: str, second: str) -> bool:
    return bool(
        _derivation_keys(first) & _lemma_keys(second)
        or _derivation_keys(second) & _lemma_keys(first)
    )


def is_correct_guess(cleaned_guess: str, secret_word: str) -> bool:
    """Accept an exact match or a singular/plural match for a noun."""
    guess_key = cleaned_guess.casefold()
    secret_key = secret_word.strip().casefold()
    if guess_key == secret_key:
        return True
    if not guess_key or re.findall(r"[\s-]+", guess_key) != re.findall(r"[\s-]+", secret_key):
        return False
    shared_lemmas = _lemma_keys(guess_key) & _lemma_keys(secret_key)
    return any(pos == "n" for _, pos in shared_lemmas)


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
    candidate_word = clean_spoken_word(word)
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

    if secret_key is not None and _is_direct_derivation(candidate_key, secret_key):
        return WordRejection("secret_word_derivation", secret_word)
    for previous_word, previous_key in history:
        if _is_direct_derivation(candidate_key, previous_key):
            return WordRejection("repeated_derivation", previous_word)

    # Temporarily disabled for the pilot without synonym validation.
    # candidate_synsets = _synset_keys(candidate_key)
    # if secret_key is not None and _share_synset(candidate_synsets, _synset_keys(secret_key)):
    #     return WordRejection("secret_word_synonym", secret_word)
    # for previous_word, previous_key in history:
    #     if _share_synset(candidate_synsets, _synset_keys(previous_key)):
    #         return WordRejection("repeated_synonym", previous_word)
    return None
