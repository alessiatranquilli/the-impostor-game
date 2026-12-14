"""Load the experiment logs and apply the shared Numberbatch inclusion rules."""

import csv
from pathlib import Path

from .numberbatch import load_numberbatch
from .pilot import load_games
from .research import has_three_rounds, word_key


def load_numberbatch_sample(project: Path, run_dir: str) -> tuple:
    """Return all logs, eligible logs, missing terms by game, candidates and embeddings."""
    games = load_games(project / run_dir)
    with (project / "data/processed/secret_words_generator.csv").open(
        encoding="utf-8-sig", newline=""
    ) as source:
        candidates = [word_key(row["word"]) for row in csv.DictReader(source)]
    if len(candidates) != 450 or len(set(candidates)) != 450 or "" in candidates:
        raise ValueError("Expected 450 unique, non-empty candidate secrets.")

    terms_by_game = {
        game["game_number"]: {word_key(game["secret_word"])} | {
            word_key(turn["accepted_word"]) for turn in game["turns"] if turn["accepted_word"]
        }
        for game in games
    }
    terms = set(candidates).union(*terms_by_game.values())
    archive = project / "data/processed/.embedding_cache/numberbatch-en-19.08.txt.gz"
    if not archive.is_file():
        raise FileNotFoundError(f"Place the English Numberbatch 19.08 archive at {archive}")
    embeddings = load_numberbatch(archive, terms)
    missing = {game_id: sorted(words - embeddings.keys()) for game_id, words in terms_by_game.items()}
    eligible = [
        game for game in games if game["status"] == "completed" and has_three_rounds(game)
        and not missing[game["game_number"]]
    ]
    return games, eligible, missing, [word for word in candidates if word in embeddings], embeddings
