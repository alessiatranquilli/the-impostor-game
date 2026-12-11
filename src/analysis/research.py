"""Compute behavioural measures from logged turns and word embeddings."""

from collections import Counter, defaultdict
from itertools import groupby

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
                    rank = secret_rank(candidate_vectors @ (non_impostor_sum / centroid_norm), secret_index) if centroid_norm else None
                turns.append({
                    "game": game_id, "turn": turn_number, "round": round_number, "position": turn["speaking_position"],
                    "player": player_id, "model": turn["model"], "impostor": is_impostor,
                    "word": word, "proximity": proximity, "alignment": alignment,
                    "gap": proximity - alignment if alignment is not None else None,
                    "rank": rank,
                })
                history_sum += vector
            rounds.append({"game": game_id, "round": round_number, "rank": rank})
    return turns, rounds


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
    "furthest": "Most distant word",
    "approach": "Strongest approach",
    "retreat": "Strongest retreat",
    "shift": "Largest word shift",
}


def player_distances(turns: list[dict], embeddings: dict[str, np.ndarray]) -> dict:
    """Calculate the three round distances and word shift for each player."""
    rounds_by_player = defaultdict(dict)
    for row in turns:
        rounds_by_player[(row["game"], row["player"])][row["round"]] = row

    measures = defaultdict(dict)
    for (game, player), rounds in rounds_by_player.items():
        distances = [1 - rounds[number]["proximity"] for number in (1, 2, 3)]
        measures[game][player] = {
            "round_distances": distances,
            "furthest": max(distances),
            "change": distances[0] - distances[2],
            "shift": 1 - cosine(embeddings[rounds[1]["word"]], embeddings[rounds[3]["word"]]),
        }
    return measures


def vote_extrema(games: list[dict], measures: dict) -> list[dict]:
    """Identify game-level extremes and attach actual roles and first votes."""
    extrema = []
    for game in games:
        ballot = first_ballot(game)
        if ballot is None:
            continue

        game_id = game["game_number"]
        counts = Counter(ballot.values())
        scores = {measure: {} for measure in VOTE_MEASURES}
        for player, features in measures[game_id].items():
            change = features["change"]
            scores["furthest"][player] = features["furthest"]
            scores["shift"][player] = features["shift"]
            if change > 1e-10:
                scores["approach"][player] = change
            elif change < -1e-10:
                scores["retreat"][player] = change

        for measure, values in scores.items():
            choose = min if measure == "retreat" else max
            extreme = choose(values.values()) if values else None
            players = [
                {"player": player, "votes": counts[player], "impostor": player == game["impostor_id"]}
                for player, value in values.items()
                if abs(value - extreme) <= 1e-10
            ]
            extrema.append({
                "game": game_id, "measure": measure, "value": extreme, "players": players,
                "ballot": ballot, "models": game["players"],
            })
    return extrema
