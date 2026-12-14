"""Score the human relatedness ratings and reviewed guesses."""

import csv
from collections import Counter, defaultdict

import numpy as np
from scipy.stats import rankdata, spearmanr

from ..game.validation import clean_spoken_word, is_correct_guess
from .research import guess_record


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def load_annotations(path):
    """Split the single validated annotation file into the two research tasks."""
    ratings, audit = [], {}
    for row in read_csv(path):
        game_id = int(row["game_id"])
        if row["annotation_type"] == "relatedness":
            ratings.append(row)
        elif row["annotation_type"] == "guess":
            if game_id in audit or row["human_category"] not in {
                "correct_in_text", "incorrect_in_text", "incorrect_standalone", "refusal", "ambiguous"
            }:
                raise ValueError(f"Duplicate or invalid guess annotation for game {game_id}")
            audit[game_id] = row
        else:
            raise ValueError(f"Unknown annotation type for game {game_id}")
    if len({r["pair_id"] for r in ratings}) != len(ratings) or len(ratings) != 90:
        raise ValueError("Expected 90 individually rated pairs.")
    return ratings, audit


def relatedness_correlations(ratings, embeddings, qwen_cache):
    """Compare both embeddings on every annotated pair using paired resampling."""
    scores = []
    with np.load(qwen_cache, allow_pickle=False) as cache:
        qwen = dict(zip(cache["words"].tolist(), cache["vectors"], strict=True))
    for rating in ratings:
        score = int(rating["score_0_to_3"])
        if score not in range(4):
            raise ValueError(f"Invalid rating for pair {rating['pair_id']}")
        secret, clue = rating["secret"], rating["clue"]
        numberbatch = float(embeddings[secret] @ embeddings[clue])
        a, b = qwen[secret], qwen[clue]
        qwen_cosine = float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))
        scores.append((score, numberbatch, qwen_cosine))
    scores = np.asarray(scores)
    human, numberbatch, qwen = scores.T
    correlations = tuple(float(spearmanr(human, metric).statistic) for metric in (numberbatch, qwen))

    indices = np.random.default_rng(42).integers(len(scores), size=(5000, len(scores)))
    ranks = rankdata(scores[indices], axis=1)
    centred = ranks - ranks.mean(axis=1, keepdims=True)
    norms = np.linalg.norm(centred, axis=1, keepdims=True)
    valid = (norms > 0).all(axis=(1, 2))
    unit = centred[valid] / norms[valid]
    paired_differences = np.sum(unit[:, :, 0] * (unit[:, :, 1] - unit[:, :, 2]), axis=1)
    interval = tuple(np.quantile(paired_differences, [.025, .975]))
    return len(scores), correlations, interval


def recovered_guess(row):
    """Apply the original lexical rule to an explicitly extracted answer."""
    if not row or row["human_category"].strip() != "correct_in_text":
        return False
    answer = clean_spoken_word(row["human_extracted_guess"])
    return bool(answer and is_correct_guess(answer, row["secret"]))


def reviewed_guess_counts(audit, games):
    """Check all recorded errors and count explicit answers satisfying the game rule."""
    complete = [game for game in games if game["status"] == "completed"]
    expected = {game["game_number"] for game in complete if guess_record(game)[1] == "Incorrect"}
    if set(audit) != expected:
        raise ValueError("The guess annotations must cover exactly the recorded incorrect guesses.")
    counts = defaultdict(Counter)
    mismatches = []
    for game in complete:
        kind, status = guess_record(game)
        model = game["players"][game["impostor_id"]]
        group = counts[model, kind]
        group["opportunities"] += 1
        group["recorded_correct"] += status == "Correct"
        row = audit.get(game["game_number"])
        if row is None:
            continue
        category = row["human_category"].strip()
        record = game["final_guess"] if kind == "Official" else game["post_game_guess"]
        if (row["secret"], row["model"], row["guess_type"], row["raw_response"]) != (
            game["secret_word"], model, kind, record["raw_text"]
        ):
            raise ValueError(f"Guess record differs from annotation for game {game['game_number']}")
        group[category] += 1
        if category == "correct_in_text":
            answer = clean_spoken_word(row["human_extracted_guess"])
            if recovered_guess(row):
                group["recovered"] += 1
            else:
                mismatches.append((game["game_number"], game["secret_word"], answer or record["word"]))
    return counts, mismatches
