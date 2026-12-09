"""Run the pilot or the full experiment without inter-game memory."""

import csv
import json
import logging
import sys
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from random import Random
from time import perf_counter

from dotenv import load_dotenv

from src.agents.models import Model
from src.agents.player import Player
from src.clients.anthropic_client import AnthropicClient
from src.clients.google_client import GoogleClient
from src.clients.ollama_client import OllamaClient
from src.clients.openai_client import OpenAIClient
from src.game.engine import run_game
from src.game.state import PlayerId


N_GAMES = 1
SEED = 42
PROJECT_DIR = Path(__file__).resolve().parents[1]


def main() -> None:
    logging.basicConfig(
        stream=sys.stdout, format="%(asctime)s %(message)s", datefmt="%H:%M:%S"
    )
    logging.getLogger("src.game.engine").setLevel(logging.INFO)

    dataset_path = PROJECT_DIR / "data" / "processed" / "secret_words_generator.csv"
    with dataset_path.open(encoding="utf-8-sig", newline="") as dataset:
        dataset_words = [row["word"].strip() for row in csv.DictReader(dataset)]
    unique_words = {word.casefold() for word in dataset_words}
    if "" in unique_words or len(unique_words) != len(dataset_words):
        raise ValueError("The dataset must contain unique, non-empty secret words.")
    if not 1 <= N_GAMES <= len(dataset_words):
        raise ValueError(f"N_GAMES must be between 1 and {len(dataset_words)}.")

    rng = Random(SEED)
    if N_GAMES < len(dataset_words):
        mode = "pilot"
        secret_words = rng.sample(dataset_words, k=N_GAMES)
    else:
        mode = "experiment"
        secret_words = dataset_words
        rng.shuffle(secret_words)

    models = list(Model)
    assignments_per_model, extra_assignments = divmod(N_GAMES, len(models))
    impostor_models = models * assignments_per_model
    impostor_models.extend(rng.sample(models, k=extra_assignments))
    rng.shuffle(impostor_models)

    load_dotenv(PROJECT_DIR / ".env")
    agents = {
        Model.GPT: Player(Model.GPT, OpenAIClient(model=Model.GPT.value)),
        Model.GEMINI: Player(Model.GEMINI, GoogleClient(model=Model.GEMINI.value)),
        Model.CLAUDE: Player(Model.CLAUDE, AnthropicClient(model=Model.CLAUDE.value)),
        Model.LLAMA: Player(Model.LLAMA, OllamaClient(model=Model.LLAMA.value)),
        Model.QWEN: Player(Model.QWEN, OllamaClient(model=Model.QWEN.value)),
    }

    run_id = datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")
    output_dir = PROJECT_DIR / "results" / mode / run_id
    output_dir.mkdir(parents=True)

    for game_number, impostor_model in enumerate(impostor_models, start=1):
        model_order = rng.sample(models, k=len(models))
        players = {
            player_id: agents[model]
            for player_id, model in zip(PlayerId, model_order, strict=True)
        }
        impostor_id = next(
            player_id for player_id, player in players.items()
            if player.model == impostor_model
        )
        # The list is already randomly ordered. Remove one secret per game.
        secret_word = secret_words.pop()
        game_seed = rng.getrandbits(64)

        print(f"[{game_number}/{N_GAMES}] Starting game", flush=True)
        started = perf_counter()
        result = run_game(players, secret_word, impostor_id, Random(game_seed))
        record = {
            "game_number": game_number,
            "mode": mode,
            "seed": SEED,
            "game_seed": game_seed,
            "elapsed_seconds": perf_counter() - started,
            **asdict(result),
        }
        output_path = output_dir / f"game_{game_number:03d}.json"
        temporary_path = output_path.with_suffix(".tmp")
        temporary_path.write_text(
            json.dumps(record, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        temporary_path.replace(output_path)
        print(f"[{game_number}/{N_GAMES}] {result.status} ({result.end_reason})", flush=True)

    print(f"Results saved in {output_dir}")


if __name__ == "__main__":
    main()
