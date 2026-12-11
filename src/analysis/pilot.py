"""Summarise and compare game logs from pilot or experiment runs."""

import json
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median


def load_games(run_dir: Path) -> list[dict]:
    """Read the saved game results from a single run directory."""
    paths = sorted(run_dir.glob("game_*.json"))
    if not paths:
        raise FileNotFoundError(f"No game logs found in {run_dir}")
    return [json.loads(path.read_text(encoding="utf-8-sig")) for path in paths]


def summarise_run(games: list[dict]) -> dict:
    """Collect game outcomes, speaking retries and request timings."""
    completed = [game for game in games if game["status"] == "completed"]
    incomplete = [game for game in games if game["status"] != "completed"]
    calls = defaultdict(list)
    rejections = Counter()
    terminal_rejections = Counter()
    model_rejections = Counter()
    examples = []
    turns = first_attempts = recovered = failed_turns = 0

    for game in games:
        players = game["players"]
        exhausted = game["end_reason"] == "speaking_attempts_exhausted"
        for index, turn in enumerate(game["turns"]):
            attempts = turn["attempts"]
            turns += 1
            if turn["accepted_word"] is None:
                failed_turns += 1
            elif len(attempts) == 1:
                first_attempts += 1
            else:
                recovered += 1

            model = turn["model"]
            for attempt in attempts:
                calls[(model, "speaking")].append(attempt["elapsed_seconds"])
                reason = attempt.get("rejection_reason")
                if reason is None:
                    continue
                rejections[reason] += 1
                model_rejections[(model, reason)] += 1
                if exhausted and index == len(game["turns"]) - 1:
                    terminal_rejections[reason] += 1
                examples.append({
                    "game": game["game_number"],
                    "round": turn["round"],
                    "player": turn["player_id"],
                    "attempt": attempt["attempt"],
                    "reason": reason,
                    "proposal": attempt.get("raw_text", ""),
                    "matched_word": attempt.get("matched_word"),
                })

        for attempt in game.get("vote_attempts", []):
            calls[(players[attempt["player_id"]], "voting")].append(attempt["elapsed_seconds"])
        if game.get("final_guess") is not None:
            model = players[game["impostor_id"]]
            calls[(model, "final guess")].append(game["final_guess"]["elapsed_seconds"])
        if game.get("post_game_guess") is not None:
            model = players[game["impostor_id"]]
            calls[(model, "post-game guess")].append(game["post_game_guess"]["elapsed_seconds"])

    return {
        "games": len(games),
        "completed": len(completed),
        "incomplete": len(incomplete),
        "completion_rate": len(completed) / len(games),
        "elapsed_seconds": sum(game["elapsed_seconds"] for game in games),
        "median_completed_seconds": median(game["elapsed_seconds"] for game in completed) if completed else None,
        "median_incomplete_seconds": median(game["elapsed_seconds"] for game in incomplete) if incomplete else None,
        "incomplete_reasons": Counter(game["end_reason"] for game in incomplete),
        "turns": turns,
        "first_attempts": first_attempts,
        "recovered_turns": recovered,
        "failed_turns": failed_turns,
        "rejections": rejections,
        "terminal_rejections": terminal_rejections,
        "model_rejections": model_rejections,
        "calls": [
            (model, phase, len(durations), median(durations), max(durations))
            for (model, phase), durations in sorted(calls.items())
        ],
        "examples": examples,
    }


def compare_games(baseline: list[dict], comparison: list[dict]) -> list[dict]:
    """Pair games by secret and mark whether the agent assignments and order match."""
    by_secret = {game["secret_word"].casefold(): game for game in baseline}
    pairs = []
    for after in comparison:
        before = by_secret.get(after["secret_word"].casefold())
        if before is None:
            continue
        matches = (
            before["players"] == after["players"]
            and before["impostor_id"] == after["impostor_id"]
            and _speaking_orders(before) == _speaking_orders(after)
        )
        pairs.append({
            "secret": before["secret_word"],
            "same_setup": matches,
            "before": before["status"],
            "after": after["status"],
        })
    return pairs


def _speaking_orders(game: dict) -> list[list[str]]:
    if "speaking_order" in game:
        return [game["speaking_order"]] * 3
    return game.get("speaking_orders", [])
