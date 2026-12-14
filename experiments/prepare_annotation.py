"""Prepare blinded relatedness pairs and a guess audit from a saved run."""

import argparse
import csv
import random
from pathlib import Path

import numpy as np

from src.analysis.evaluation import guess_diagnostic
from src.analysis.research import word_key
from src.analysis.sample import load_numberbatch_sample
from src.game.validation import is_correct_guess


ROOT = Path(__file__).resolve().parents[1]
QWEN_CACHE = ROOT / "data/processed/.embedding_cache/Qwen--Qwen3-Embedding-0.6B--plain-normalized.npz"
ROLES = ("non-impostor", "impostor")


def write_rows(path, header, rows):
    with path.open("x", encoding="utf-8-sig", newline="") as output:
        writer = csv.writer(output)
        writer.writerow(header)
        writer.writerows(rows)


def draw_pairs(completed, embeddings, qwen_words, seed=42):
    """Draw one pair per game and keep a separate cache-covered sample."""
    rng = random.Random(seed)
    options = {role: {} for role in ROLES}
    for game in sorted(completed, key=lambda g: g["game_number"]):
        secret = word_key(game["secret_word"])
        if secret not in embeddings:
            continue
        for turn in game["turns"]:
            clue = word_key(turn["accepted_word"] or "")
            if clue in embeddings and not is_correct_guess(clue, secret):
                options[turn["role"]].setdefault(game["game_number"], []).append((secret, clue))

    sample = []
    games_used = set()
    pairs_used = set()
    for label, per_role in (("general", 30), ("shared_cache", 15)):
        for role in ROLES:
            game_ids = sorted(options[role])
            rng.shuffle(game_ids)
            drawn = 0
            for game_id in game_ids:
                if game_id in games_used:
                    continue
                pairs = [pair for pair in options[role][game_id] if pair not in pairs_used and
                         (label == "general" or all(word in qwen_words for word in pair))]
                if pairs:
                    pair = rng.choice(pairs)
                    sample.append((label, role, game_id, *pair))
                    games_used.add(game_id)
                    pairs_used.add(pair)
                    drawn += 1
                if drawn == per_role:
                    break
            if drawn < per_role:
                raise ValueError(f"{label}, {role}: {drawn} eligible pairs for a target of {per_role}.")
    rng.shuffle(sample)
    return list(enumerate(sample, start=1))


def prepare(run_dir, output_dir):
    games, _, _, _, embeddings = load_numberbatch_sample(ROOT, str(run_dir.resolve()))
    completed = [game for game in games if game["status"] == "completed"]
    with np.load(QWEN_CACHE, allow_pickle=False) as cache:
        qwen_words = set(cache["words"].tolist())
    sample = draw_pairs(completed, embeddings, qwen_words)

    review = []
    for game in completed:
        kind, status, diagnostic, raw = guess_diagnostic(game)
        if status != "Incorrect":
            continue
        model = game["players"][game["impostor_id"]]
        review.append((game["game_number"], kind, model, diagnostic, raw,
                       game["secret_word"], "", "", ""))
    review.sort(key=lambda row: (row[3] == "Short incorrect response", row[0]))

    output_dir.mkdir(parents=True, exist_ok=False)
    write_rows(output_dir / "relatedness_to_annotate.csv",
               ("pair_id", "secret", "clue", "score_0_to_3", "notes"),
               [(i, s, w, "", "") for i, (_, _, _, s, w) in sample])
    write_rows(output_dir / "relatedness_sampling_key.csv",
               ("pair_id", "sample", "role", "game_id", "qwen_cached"),
               [(i, label, role, game, int(s in qwen_words and w in qwen_words))
                for i, (label, role, game, s, w) in sample])
    write_rows(output_dir / "guess_review.csv",
               ("game_id", "guess_type", "model", "automatic_diagnostic", "raw_response",
                "secret", "human_extracted_guess", "human_category", "human_notes"), review)
    metadata = (
        f"Run: {run_dir.name}\nSaved logs: {len(games)}\nCompleted games: {len(completed)}\n"
        f"Pairs: {len(sample)}\nGuess responses for review: {len(review)}\nSeed: 42\n"
    )
    (output_dir / "snapshot.txt").write_text(metadata, encoding="utf-8")
    print(metadata)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_directory", type=Path)
    parser.add_argument("new_output_directory", type=Path)
    args = parser.parse_args()
    prepare(args.run_directory, args.new_output_directory)
