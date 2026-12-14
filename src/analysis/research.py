"""Compute behavioural measures from logged turns and word embeddings."""

from collections import Counter, defaultdict
from itertools import combinations, groupby
from statistics import mean

import numpy as np


def word_key(word: str) -> str:
    """Match the lower-case representation used in the embedding checks."""
    return word.strip().lower()


def has_three_rounds(game: dict) -> bool:
    """Require one accepted word from each player in every speaking round."""
    observed = [(turn["round"], turn["player_id"]) for turn in game["turns"]]
    expected = {(round_number, player) for round_number in range(1, 4) for player in game["players"]}
    return (
        len(observed) == len(expected)
        and set(observed) == expected
        and all(turn["accepted_word"] for turn in game["turns"])
    )


def first_ballot(game: dict) -> dict[str, str] | None:
    """Return a complete first ballot, even if a later phase failed."""
    rounds = game.get("votes", [])
    players = game["players"]
    if not rounds or set(rounds[0]) != set(players):
        return None
    ballot = rounds[0]
    return ballot if all(target in players and player != target for player, target in ballot.items()) else None


def guess_record(game: dict) -> tuple[str, str]:
    """Return the guess type and evaluation status for a game."""
    if game.get("final_guess") is not None or game.get("selected_player_id") == game["impostor_id"]:
        kind, guess = "Official", game.get("final_guess")
    elif game.get("post_game_guess") is not None or game["end_reason"] in {"impostor_not_identified", "tied_runoff"}:
        kind, guess = "Post-game", game.get("post_game_guess")
    else:
        return "Unavailable", "Missing"
    if not guess:
        return kind, "Missing"
    if guess.get("error"):
        return kind, "Failed"
    if not word_key(guess.get("word") or "") or guess.get("correct") is None:
        return kind, "Missing"
    return kind, "Correct" if guess["correct"] else "Incorrect"


def first_round_distance(games, turns):
    """Compare the impostor's first clue with the least similar informed clue."""
    first = defaultdict(list)
    for row in turns:
        if row["round"] == 1:
            first[row["game"]].append(row)
    for game in games:
        rows = first[game["game_number"]]
        impostor = next(r for r in rows if r["impostor"])
        lowest = min(r["proximity"] for r in rows if not r["impostor"])
        yield (impostor["position"], impostor["proximity"], lowest,
               impostor["proximity"] < lowest, game["selected_player_id"] == game["impostor_id"])


def impostor_word_profiles(games: list[dict], turns: list[dict]) -> list[dict]:
    """Summarise the accepted words and final identification of each impostor."""
    from ..game.validation import is_correct_guess

    by_game = defaultdict(list)
    for row in turns:
        if row["impostor"]:
            by_game[row["game"]].append(row)

    profiles = []
    for game in games:
        rows = by_game[game["game_number"]]
        if not rows:
            continue
        secret = game["secret_word"]
        alignments = [row["alignment"] for row in rows if row["alignment"] is not None]
        profiles.append({
            "game": game["game_number"],
            "model": rows[0]["model"],
            "secret": secret,
            "identified": game.get("selected_player_id") == game["impostor_id"],
            "mean_proximity": mean(row["proximity"] for row in rows),
            "max_proximity": max(row["proximity"] for row in rows),
            "mean_alignment": mean(alignments) if alignments else None,
            "matching_words": [
                (row["round"], row["word"]) for row in rows if is_correct_guess(row["word"], secret)
            ],
        })
    return profiles


def cosine(first: np.ndarray, second: np.ndarray) -> float:
    """Return cosine for two unit-normalised word embeddings."""
    return float(np.clip(first @ second, -1.0, 1.0))


def secret_rank(scores: np.ndarray, secret_index: int) -> float:
    """Rank the secret in descending score order, averaging tied positions."""
    score = scores[secret_index]
    ties = np.isclose(scores, score, rtol=0, atol=1e-10)
    return float(1 + np.count_nonzero((scores > score) & ~ties) + (np.count_nonzero(ties) - 1) / 2)


def measure_games(
    games: list[dict], candidates: list[str], embeddings: dict[str, np.ndarray]
) -> tuple[list[dict], list[dict]]:
    """Return one row per speaking turn and one row per completed round."""
    candidate_index = {word: index for index, word in enumerate(candidates)}
    candidate_vectors = np.stack([embeddings[word] for word in candidates])
    turns, rounds = [], []
    for game in games:
        game_id = game["game_number"]
        secret = word_key(game["secret_word"])
        secret_index = candidate_index[secret]
        history_sum = np.zeros_like(embeddings[secret])
        non_impostor_sum = np.zeros_like(history_sum)
        rank = None
        margin = None
        turn_number = 0
        for round_number, round_turns in groupby(game["turns"], key=lambda turn: turn["round"]):
            for turn in round_turns:
                turn_number += 1
                player_id = turn["player_id"]
                word = word_key(turn["accepted_word"])
                vector = embeddings[word]
                history_norm = np.linalg.norm(history_sum)
                # The sum and centroid point in the same direction.
                alignment = cosine(vector, history_sum / history_norm) if history_norm else None
                proximity = cosine(vector, embeddings[secret])
                is_impostor = player_id == game["impostor_id"]
                if not is_impostor:
                    non_impostor_sum += vector
                    centroid_norm = np.linalg.norm(non_impostor_sum)
                    if centroid_norm:
                        scores = candidate_vectors @ (non_impostor_sum / centroid_norm)
                        rank = secret_rank(scores, secret_index)
                        margin = float(scores[secret_index] - np.delete(scores, secret_index).max())
                    else:
                        rank = margin = None
                turns.append({
                    "game": game_id, "turn": turn_number, "round": round_number, "position": turn["speaking_position"],
                    "player": player_id, "model": turn["model"], "impostor": is_impostor,
                    "word": word, "proximity": proximity, "alignment": alignment,
                    "gap": proximity - alignment if alignment is not None else None,
                    "rank": rank,
                })
                history_sum += vector
            rounds.append({"game": game_id, "round": round_number, "rank": rank, "margin": margin})
    return turns, rounds


def subset_hits(vectors, vocabulary, target):
    """Top-one indicator for every subset, indexed by a bit per clue.

    A prefix of a uniform permutation is a uniform subset at that length.
    Sum dot products before normalisation and scale the tie tolerance by
    the norm of the sum. Mask zero is unused.
    """
    size = 1 << len(vectors)
    scores = np.empty((size, len(vocabulary)), dtype=float)
    scores[0] = 0
    gram = vectors @ vectors.T
    squared = np.zeros(size)
    for i, row in enumerate(vectors @ vocabulary.T):
        bit = 1 << i
        scores[bit:2 * bit] = scores[:bit] + row
        # Squared norm after adding clue i to each previous subset.
        cross = np.zeros(bit)
        for j in range(i):
            half = 1 << j
            cross[half:2 * half] = cross[:half] + gram[i, j]
        squared[bit:2 * bit] = squared[:bit] + gram[i, i] + 2 * cross
    secret = scores[:, target].copy()
    scores[:, target] = -np.inf
    return (squared > 0) & (secret - scores.max(axis=1) > 1e-10 * np.sqrt(squared.clip(min=0)))


def disclosure_curves(games, clues, candidates, embeddings):
    """Keep one row per game so all subsequent contrasts can resample games."""
    grouped = defaultdict(list)
    for row in clues:
        if not row["impostor"]:
            grouped[row["game"]].append(row)
    vocabulary = np.stack([embeddings[w] for w in candidates]).astype(float)
    lengths = np.array([mask.bit_count() for mask in range(4096)])
    counts = np.bincount(lengths)[1:]
    bits = 1 << np.arange(12)
    result = {}
    for game in games:
        gid = game["game_number"]
        rows = sorted(grouped[gid], key=lambda row: row["turn"])
        if len(rows) != 12 or any(row["rank"] is None for row in rows):
            raise ValueError(f"Expected 12 ranked non-impostor clues in game {gid}")
        vectors = np.stack([embeddings[row["word"]] for row in rows]).astype(float)
        hits = subset_hits(vectors, vocabulary, candidates.index(word_key(game["secret_word"])))
        observed = np.array([row["rank"] == 1 for row in rows], dtype=float)
        if not np.array_equal(observed, hits[np.cumsum(bits)]):
            raise ValueError(f"Ranking mismatch in game {gid}")
        by_model = defaultdict(list)
        for bit, row in zip(bits, rows):
            by_model[row["model"]].append(bit)
        if len(by_model) != 4 or any(len(v) != 3 for v in by_model.values()):
            raise ValueError(f"Expected three clues per informed model in game {gid}")
        prompt, status = guess_record(game)
        if prompt == "Post-game":
            outcome = "Not identified"
        elif prompt == "Official" and status in ("Correct", "Incorrect"):
            outcome = f"Identified, {status.lower()} guess"
        else:
            raise ValueError(f"Unresolved outcome for game {gid}")
        result[gid] = {
            "observed": observed,
            "random": np.bincount(lengths, weights=hits)[1:] / counts,
            "single": hits[bits].reshape(3, 4).mean(axis=1),
            "models": {m: hits[np.cumsum(b)].astype(float) for m, b in by_model.items()},
            "outcome": outcome,
        }
    return result


def non_impostor_disclosure(turns, games, candidates, embeddings):
    """Measure how strongly each non-impostor's words distinguish the secret."""
    candidate_index = {word: index for index, word in enumerate(candidates)}
    candidate_vectors = np.stack([embeddings[word] for word in candidates])
    secrets = {game["game_number"]: word_key(game["secret_word"]) for game in games}
    words = sorted({row["word"] for row in turns if not row["impostor"]})
    scores_by_word = dict(zip(words, np.stack([embeddings[word] for word in words]) @ candidate_vectors.T,
                              strict=True)) if words else {}
    rounds_by_player = defaultdict(dict)
    for row in turns:
        if not row["impostor"]:
            rounds_by_player[(row["game"], row["player"])][row["round"]] = row

    profiles = []
    for (game, player), rounds in rounds_by_player.items():
        if set(rounds) != {1, 2, 3}:
            continue
        ordered = [rounds[number] for number in (1, 2, 3)]
        secret = secrets[game]
        words = [row["word"] for row in ordered]
        ranks = [secret_rank(scores_by_word[word], candidate_index[secret]) for word in words]
        profiles.append({
            "game": game, "player": player, "model": ordered[0]["model"],
            "proximity": mean(row["proximity"] for row in ordered),
            "mean_log_rank": float(np.log10(ranks).mean()),
        })
    return profiles


def disclosure_proximity_bands(profiles):
    """Summarise player-level ranks by pooled proximity tertile and model."""
    bands = ("Low proximity", "Middle proximity", "High proximity")
    cutoffs = np.quantile([row["proximity"] for row in profiles], [1 / 3, 2 / 3])
    groups = defaultdict(list)
    for row in profiles:
        index = np.searchsorted(cutoffs, row["proximity"], side="right")
        groups[(bands[index], row["model"])].append(row)

    summaries = {
        key: {
            "proximity": np.percentile([row["proximity"] for row in rows], [25, 50, 75]),
            "rank": np.percentile([10 ** row["mean_log_rank"] for row in rows], [25, 50, 75]),
        }
        for key, rows in groups.items()
    }
    return bands, cutoffs, summaries


def game_means(rows, measure):
    """Give each game equal weight when multiple speakers contribute."""
    groups = defaultdict(list)
    for row in rows:
        if row[measure] is not None:
            groups[row["game"]].append(row[measure])
    return [mean(values) for values in groups.values()]


def role_samples(games, turns):
    """Compare the roles on identical games within each round and restriction."""
    from ..game.validation import is_correct_guess

    secrets = {g["game_number"]: g["secret_word"] for g in games}
    later = {g["game_number"] for g in games if g["speaking_order"][0] != g["impostor_id"]}
    matches = {(row["game"], row["round"]) for row in turns if row["impostor"]
               and is_correct_guess(row["word"], secrets[row["game"]])}
    never_matched = set(secrets) - {game for game, _ in matches}
    for r in (1, 2, 3):
        current = [row for row in turns if row["round"] == r]
        for label, ids in (
            ("All games", set(secrets)),
            ("Impostor spoke second or later", later),
            ("No match in this round", {g for g in secrets if (g, r) not in matches}),
            ("No match in any round", never_matched),
        ):
            by_role = [game_means([row for row in current if row["game"] in ids
                                       and row["impostor"] == role], "proximity")
                       for role in (False, True)]
            yield r, label, len(ids), *by_role


def role_comparisons(games, turns):
    """Report the mean proximity of each role for the same set of games."""
    for r, label, size, informed, impostor in role_samples(games, turns):
        yield r, label, size, mean(informed), mean(impostor)


def round_changes(rows: list[dict], *, value: str = "proximity", improvement: bool = False) -> dict:
    """Compute each player's paired change, then group the changes by game."""
    by_player = defaultdict(dict)
    for row in rows:
        if row[value] is not None:
            by_player[(row["game"], row.get("player"))][row["round"]] = row[value]
    changes = defaultdict(list)
    for (game, _), rounds in by_player.items():
        if 1 in rounds and 3 in rounds:
            change = rounds[3] - rounds[1]
            changes[game].append(-change if improvement else change)
    return changes


VOTE_MEASURES = {
    "distance_range": "Range of secret distances",
    "mean_distance": "Mean distance to the secret",
    "word_diversity": "Mean distance between words",
    "approach": "Approach to the secret from R1 to R3",
}


def player_distances(turns: list[dict], embeddings: dict[str, np.ndarray]) -> dict:
    """Measure distance to the secret and diversity across a player's words."""
    rounds_by_player = defaultdict(dict)
    for row in turns:
        rounds_by_player[(row["game"], row["player"])][row["round"]] = row

    measures = defaultdict(dict)
    for (game, player), rounds in rounds_by_player.items():
        distances = [1 - rounds[number]["proximity"] for number in (1, 2, 3)]
        words = [embeddings[rounds[number]["word"]] for number in (1, 2, 3)]
        measures[game][player] = {
            "max_distance": max(distances),
            "distance_range": max(distances) - min(distances),
            "mean_distance": mean(distances),
            "word_diversity": mean(1 - cosine(a, b) for a, b in combinations(words, 2)),
            "approach": distances[0] - distances[2],
        }
    return measures


def player_vote_profiles(games: list[dict], measures: dict) -> tuple[list[dict], list[dict]]:
    """Link word measures to first votes from non-impostors and ballot comparisons."""
    profiles, choices = [], []
    for game in games:
        ballot = first_ballot(game)
        if ballot is None:
            continue

        game_id = game["game_number"]
        impostor = game["impostor_id"]
        counts = Counter(target for voter, target in ballot.items() if voter != impostor)
        for player, features in measures[game_id].items():
            eligible = len(ballot) - 1 - (player != impostor)
            profiles.append({
                "game": game_id, "player": player, "impostor": player == impostor,
                "votes": counts[player], "eligible_voters": eligible,
                "vote_share": counts[player] / eligible, **features,
            })
        for voter, target in ballot.items():
            if voter == impostor:
                continue
            alternatives = [features for player, features in measures[game_id].items()
                            if player not in {voter, target}]
            choices.append({
                "model": game["players"][voter],
                **{measure: measures[game_id][target][measure]
                   - mean(other[measure] for other in alternatives) for measure in VOTE_MEASURES},
            })
    return profiles, choices
