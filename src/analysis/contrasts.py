"""Exploratory comparisons with games as the independent sampling units."""

from collections import defaultdict
from statistics import mean

import numpy as np

from .research import first_ballot, guess_record, word_key
from ..game.validation import is_correct_guess


def holm(p_values):
    """Control family-wise error for a named set of comparisons."""
    ordered = sorted(p_values, key=p_values.get)
    adjusted = {}
    maximum = 0.
    for i, key in enumerate(ordered):
        maximum = max(maximum, (len(ordered) - i) * p_values[key])
        adjusted[key] = min(1., maximum)
    return adjusted


def policy_means(rows, game_ids):
    """Keep accuracy, agreement and actual accuracy paired within each game."""
    grouped = defaultdict(lambda: defaultdict(list))
    for gid, _, policy, hit, agreement, actual in rows:
        if gid in game_ids:
            grouped[policy][gid].append((hit, agreement, actual))
    return {policy: np.array([np.mean(group, axis=0) for group in games.values()])
            for policy, games in grouped.items()}


def model_agreement(rows, game_ids, models, rules):
    """Each model casts at most one informed vote per game."""
    grouped = defaultdict(list)
    for gid, voter, rule, _, agreement, _ in rows:
        if gid in game_ids:
            grouped[voter, rule].append(agreement)
    sizes = [len(grouped[model, rules[0]]) for model in models]
    rates = [[mean(grouped[model, rule]) for rule in rules] for model in models]
    return sizes, rates


def group_difference(left, right, seed=42):
    """Estimate a difference of two independent group means in percentage points."""
    rng = np.random.default_rng(seed)
    samples = []
    for group in (left, right):
        if not len(group):
            return "Unavailable"
        samples.append(rng.choice(group, (5000, len(group))).mean(axis=1))
    low, high = 100 * np.quantile(samples[0] - samples[1], [.025, .975])
    return f"{100 * (np.mean(left) - np.mean(right)):+.1f} [{low:+.1f}, {high:+.1f}]"


def match_summary(games):
    """Group outcomes by the first occurrence of an accepted secret form."""
    grouped = defaultdict(list)
    for game in games:
        impostor = game["impostor_id"]
        secret = game["secret_word"]
        match = next((turn for turn in game["turns"] if turn["player_id"] == impostor
                      and is_correct_guess(turn["accepted_word"], secret)), None)
        label = "No match"
        if match:
            label = "Exact" if word_key(match["accepted_word"]) == word_key(secret) else "Variant"
        ballot = first_ballot(game)
        kind, status = guess_record(game)
        result = {
            "Vote share": list(ballot.values()).count(impostor) / 4 if ballot else None,
            "Identified": game["selected_player_id"] == impostor,
            "Impostor win": game["winner"] == "impostor",
            kind: status == "Correct",
        }
        grouped[label].append(result)
        if match:
            grouped["Any match"].append(result)
            grouped[f"Round {match['round']}"].append(result)
    return grouped


def history_contrasts(games, embeddings):
    """Keep earlier rounds fixed and vary who preceded the speaker this round."""
    grouped = defaultdict(list)
    for game in games:
        turns = game["turns"]
        vectors = np.stack([embeddings[word_key(t["accepted_word"])] for t in turns])
        similarity = vectors @ vectors.T
        within_game = defaultdict(list)
        for i, turn in enumerate(turns):
            others = [j for j, t in enumerate(turns) if t["player_id"] != turn["player_id"]]
            prior = [j for j in others if j < i]
            if not prior:
                continue
            role = "Impostor" if turn["player_id"] == game["impostor_id"] else "Non-impostor"
            r = turn["round"]
            previous = [j for j in others if turns[j]["round"] < r]
            peers = [j for j in others if turns[j]["round"] == r]
            k = len(prior) - len(previous)
            observed = similarity[i, prior].mean()
            within_game[role, r, "Observed"].append(observed)
            if 0 < k < len(peers):
                expected = (similarity[i, previous].sum() + k * similarity[i, peers].mean()) / len(prior)
                within_game[role, r, "Excess"].append(observed - expected)
        for key, values in within_game.items():
            grouped[key].append(mean(values))
    return grouped


def adjusted_margins(rows, margins):
    """Within-game OLS with proximity, round and model effects and clustered SEs."""
    models = sorted({row["model"] for row in rows})
    groups = defaultdict(list)
    for row in rows:
        features = [row["proximity"], row["round"] == 2, row["round"] == 3]
        features.extend(row["model"] == model for model in models[1:])
        groups[row["game"]].append([*features, margins[row["game"], row["player"]][row["round"] - 1]])
    blocks = [np.asarray(block) - np.mean(block, axis=0) for block in groups.values()]
    data = np.vstack(blocks)
    x, y = data[:, :-1], data[:, -1]
    beta = np.linalg.lstsq(x, y, rcond=None)[0]
    inverse = np.linalg.pinv(x.T @ x)
    scores = np.stack([b[:, :-1].T @ (b[:, -1] - b[:, :-1] @ beta) for b in blocks])
    se = np.sqrt(np.diag(inverse @ scores.T @ scores @ inverse))
    return models[0], list(zip(models[1:], beta[3:], se[3:], strict=True))
