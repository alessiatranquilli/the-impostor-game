"""Run the pilot or the full experiment."""

import argparse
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
from filelock import FileLock, Timeout

from src.agents.models import Model
from src.agents.player import Player, thinking_logger
from src.clients.anthropic_client import AnthropicClient
from src.clients.google_client import GoogleClient
from src.clients.ollama_client import OllamaClient
from src.clients.openai_client import OpenAIClient
from src.game.engine import run_game
from src.game.state import PlayerId


N_GAMES = 10
SEED = 42
PRINT_THINKING = True  # Controls console output. Returned thinking is saved in the JSON logs.
PROJECT_DIR = Path(__file__).resolve().parents[1]
PLAN_NAME = "run_plan.json"


def write_json(path: Path, record: dict) -> None:
    temporary_path = path.with_suffix(".tmp")
    temporary_path.write_text(
        json.dumps(record, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    temporary_path.replace(path)


def make_plan(total_games: int) -> dict:
    dataset_path = PROJECT_DIR / "data" / "processed" / "secret_words_generator.csv"
    with dataset_path.open(encoding="utf-8-sig", newline="") as dataset:
        dataset_words = [row["word"].strip() for row in csv.DictReader(dataset)]
    unique_words = {word.casefold() for word in dataset_words}
    if "" in unique_words or len(unique_words) != len(dataset_words):
        raise ValueError("The dataset must contain unique, non-empty secret words.")
    if not 1 <= total_games <= len(dataset_words):
        raise ValueError(f"The total must be between 1 and {len(dataset_words)}.")

    rng = Random(SEED)
    if total_games < len(dataset_words):
        mode = "pilot"
        secret_words = rng.sample(dataset_words, k=total_games)
    else:
        mode = "experiment"
        secret_words = dataset_words
        rng.shuffle(secret_words)

    models = list(Model)
    assignments_per_model, extra_assignments = divmod(total_games, len(models))
    impostor_models = models * assignments_per_model
    impostor_models.extend(rng.sample(models, k=extra_assignments))
    rng.shuffle(impostor_models)

    games = []
    for game_number, impostor_model in enumerate(impostor_models, start=1):
        model_order = rng.sample(models, k=len(models))
        players = dict(zip(PlayerId, model_order, strict=True))
        impostor_id = next(player for player, model in players.items() if model == impostor_model)
        games.append({
            "game_number": game_number,
            "secret_word": secret_words.pop(),
            "players": players,
            "impostor_id": impostor_id,
            "game_seed": rng.getrandbits(64),
        })
    return {"seed": SEED, "mode": mode, "games": games}


def make_agents() -> dict[Model, Player]:
    load_dotenv(PROJECT_DIR / ".env")
    return {
        Model.GPT: Player(
            Model.GPT, OpenAIClient(model=Model.GPT.value, thinking_summary=True)
        ),
        Model.GEMINI: Player(
            Model.GEMINI, GoogleClient(model=Model.GEMINI.value, thinking_summary=True)
        ),
        Model.CLAUDE: Player(
            Model.CLAUDE, AnthropicClient(model=Model.CLAUDE.value, thinking_summary=True)
        ),
        Model.LLAMA: Player(Model.LLAMA, OllamaClient(model=Model.LLAMA.value)),
        Model.QWEN: Player(Model.QWEN, OllamaClient(model=Model.QWEN.value, think=False)),
    }


def run_batch(output_dir: Path, plan: dict, max_games: int | None) -> None:
    games = plan["games"]
    total = len(games)
    pending = []
    for game in games:
        output_path = output_dir / f"game_{game['game_number']:03d}.json"
        if not output_path.is_file():
            pending.append((game, output_path))
            continue
        record = json.loads(output_path.read_text(encoding="utf-8"))
        if any(record.get(key) != value for key, value in game.items()):
            raise ValueError(f"Saved result does not match the run plan: {output_path}")

    saved = total - len(pending)
    print(f"Run directory: {output_dir}", flush=True)
    print(f"{saved}/{total} game results saved.", flush=True)
    if not pending:
        return

    expected_models = set(Model)
    if any(set(game["players"].values()) != expected_models for game in games):
        raise ValueError("The configured model IDs differ from the run plan. Restore the original IDs to resume.")
    agents = make_agents()
    for game, output_path in pending[:max_games]:
        game_number = game["game_number"]
        players = {PlayerId(player): agents[Model(model)] for player, model in game["players"].items()}
        print(f"[{game_number}/{total}] Starting game", flush=True)
        started = perf_counter()
        result = run_game(players, game["secret_word"], PlayerId(game["impostor_id"]), Random(game["game_seed"]))
        record = {
            "game_number": game_number,
            "mode": plan["mode"],
            "seed": plan["seed"],
            "game_seed": game["game_seed"],
            "elapsed_seconds": perf_counter() - started,
            **asdict(result),
        }
        write_json(output_path, record)
        saved += 1
        print(f"[{game_number}/{total}] {result.status} ({result.end_reason})", flush=True)

    print(f"{saved}/{total} game results saved.", flush=True)
    if saved < total:
        print(f'Resume with: python -m experiments.run_experiment --resume "{output_dir}"', flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    run = parser.add_mutually_exclusive_group()
    run.add_argument("--total-games", type=int, help=f"size of a new run (default: {N_GAMES})")
    run.add_argument("--resume", type=Path, help="directory of an existing run")
    parser.add_argument("--max-games", type=int, help="maximum number of games to run in this invocation")
    args = parser.parse_args()
    if args.max_games is not None and args.max_games < 1:
        parser.error("--max-games must be positive")

    logging.basicConfig(stream=sys.stdout, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    logging.getLogger("src.game.engine").setLevel(logging.INFO)
    thinking_logger.setLevel(logging.INFO if PRINT_THINKING else logging.WARNING)

    if args.resume is None:
        try:
            plan = make_plan(N_GAMES if args.total_games is None else args.total_games)
        except ValueError as error:
            parser.error(str(error))
        run_id = datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")
        output_dir = PROJECT_DIR / "results" / plan["mode"] / run_id
        output_dir.mkdir(parents=True)
        write_json(output_dir / PLAN_NAME, plan)
    else:
        output_dir = args.resume.resolve()
        if not (output_dir / PLAN_NAME).is_file():
            parser.error(f"No {PLAN_NAME} found in {output_dir}. Use the directory printed when starting the run.")

    try:
        with FileLock(output_dir / ".run.lock", timeout=0):
            plan = json.loads((output_dir / PLAN_NAME).read_text(encoding="utf-8"))
            run_batch(output_dir, plan, args.max_games)
    except Timeout:
        parser.exit(1, f"This run is already active: {output_dir}\n")
    except KeyboardInterrupt:
        parser.exit(130, f'\nRun stopped. Resume with: python -m experiments.run_experiment --resume "{output_dir}"\n')


if __name__ == "__main__":
    main()
