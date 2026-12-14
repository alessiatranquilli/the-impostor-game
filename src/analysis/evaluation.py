"""Reference policies and descriptive measures for recorded games."""

import re
from collections import Counter, defaultdict
from statistics import mean

import numpy as np

from ..game.validation import clean_spoken_word, is_correct_guess
from .research import cosine, first_ballot, guess_record, word_key


def non_impostor_ballots(games):
    """Yield the voter, choice and recorded order of eligible candidates."""
    for game in games:
        ballot = first_ballot(game)
        if ballot is None:
            continue
        orders = {
            attempt["player_id"]: attempt["eligible_player_ids"]
            for attempt in game["vote_attempts"] if attempt["voting_round"] == 1
        }
        for voter, target in ballot.items():
            if voter != game["impostor_id"]:
                yield game, voter, target, orders[voter]


def secret_speakers(game, *, exact=False):
    """Return speakers who used the secret or an accepted noun variant."""
    secret = game["secret_word"]
    speakers = set()
    for turn in game["turns"]:
        word = turn["accepted_word"]
        if word and (word_key(word) == word_key(secret) or
                     (not exact and is_correct_guess(word, secret))):
            speakers.add(turn["player_id"])
    return speakers


def bootstrap_mean_interval(values, draws=5000, seed=42):
    """Return a mean and percentile interval from one value per game."""
    values = np.asarray(list(values), dtype=float)
    if not values.size:
        return None
    indices = np.random.default_rng(seed).integers(len(values), size=(draws, len(values)))
    lower, upper = np.quantile(values[indices].mean(axis=1), [.025, .975])
    return float(values.mean()), float(lower), float(upper)


def independent_difference(first, second, draws=5000, seed=42):
    """Pointwise intervals for two disjoint groups, resampling whole trajectories."""
    rng = np.random.default_rng(seed)
    first, second = np.asarray(first), np.asarray(second)
    means = [group[rng.integers(len(group), size=(draws, len(group)))].mean(axis=1)
             for group in (first, second)]
    low, high = np.quantile(means[0] - means[1], [.025, .975], axis=0)
    return list(zip(first.mean(axis=0) - second.mean(axis=0), low, high))


def bootstrap_mean(values, draws=5000, seed=42):
    estimate = bootstrap_mean_interval(values, draws, seed)
    if estimate is None:
        return "Unavailable"
    centre, lower, upper = estimate
    return f"{centre:+.1%} [{lower:+.1%}, {upper:+.1%}]"


def voting_cues(ballots, position):
    """Count votes where the exact-word speaker is outside the specified list position."""
    results = defaultdict(Counter)
    for game, voter, target, options in ballots:
        impostor = game["impostor_id"]
        candidate = options[position]
        if impostor == candidate or impostor not in secret_speakers(game, exact=True):
            continue
        category = "speaker" if target == impostor else "position" if target == candidate else "other"
        results[game["players"][voter]][category] += 1
    return results


SEMANTIC_RULES = {
    "approach": "Approach",
    "distance_range": "Range",
    "mean_distance": "Mean distance",
    "max_distance": "Max distance",
    "word_diversity": "Diversity",
}


def voting_policies(games, measures):
    """Score each semantic rule against both the true role and the recorded vote."""
    for game, voter, target, options in non_impostor_ballots(games):
        impostor = game["impostor_id"]
        features = measures[game["game_number"]]
        for key, label in SEMANTIC_RULES.items():
            scores = {player: features[player][key] for player in options}
            best = max(scores.values())
            choices = [player for player, score in scores.items()
                       if np.isclose(score, best, rtol=0, atol=1e-10)]
            yield (game["game_number"], game["players"][voter], label,
                   (impostor in choices) / len(choices),
                   (target in choices) / len(choices), int(target == impostor))


def gap_to_alternative(vector, candidate_vectors, secret_index):
    """Return the secret's cosine minus the best alternative's cosine."""
    scores = candidate_vectors @ vector
    alternatives = np.delete(scores, secret_index)
    return float(scores[secret_index] - alternatives.max())


def guess_diagnostic(game):
    """Flag verbose responses and recover only explicitly quoted final guesses."""
    kind, status = guess_record(game)
    record = (game.get("final_guess") if kind == "Official"
              else game.get("post_game_guess")) or {}
    raw = record.get("raw_text") or record.get("word") or ""
    if status != "Incorrect":
        return kind, status, status, raw
    word = record["word"]
    if len(word.split()) <= 3:
        return kind, status, "Short incorrect response", raw
    # Require explicit guess wording and a single quoted answer at the end.
    match = re.search(
        r"""\b(?:guess|secret word)\b[^"“\n]*["“]([^"”\n]+)["”]\s*[.!]?\s*$""",
        raw.strip(), flags=re.IGNORECASE,
    )
    if match and len(match[1].split()) <= 3:
        candidate = clean_spoken_word(match[1])
        correct = is_correct_guess(candidate, game["secret_word"])
        return kind, status, "Explicit quoted " + ("correct" if correct else "incorrect"), raw
    if re.match(r"^(?:I (?:cannot|can't|can’t|won't)|I'm sorry[, ]+but I (?:cannot|can't))\b",
                raw.strip(), flags=re.IGNORECASE):
        return kind, status, "Apparent refusal", raw
    return kind, status, "Verbose, requires review", raw


def first_round_alignment(game, embeddings):
    """Compare preceding other players with same-size subsets from round one."""
    turns = [turn for turn in game["turns"] if turn["round"] == 1]
    vectors = [embeddings[word_key(turn["accepted_word"])] for turn in turns]
    for position in range(1, len(turns)):
        current = vectors[position]
        other = vectors[:position] + vectors[position + 1:]
        # Mean pairwise cosine avoids rescaling by the norm of the history.
        observed = mean(cosine(current, vector) for vector in vectors[:position])
        # Every other clue has the same inclusion probability under permutation.
        reference = mean(cosine(current, vector) for vector in other)
        yield turns[position]["player_id"], position + 1, observed, reference
