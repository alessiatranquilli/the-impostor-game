"""Build model messages from a player's view of the game."""

import json
from enum import StrEnum
from pathlib import Path

from ..game.state import PlayerId


PROMPTS_DIR = Path(__file__).resolve().parents[2] / "prompts"


class Turn(StrEnum):
    SPEAKING = "speaking"
    VOTING = "voting"
    WORD_GUESSING = "word_guessing"


TURN_PROMPTS = {
    Turn.SPEAKING: "speaking_turn_prompt.txt",
    Turn.VOTING: "voting_turn_prompt.txt",
    Turn.WORD_GUESSING: "final_guess_prompt.txt",
}


def build_messages(
    turn: Turn,
    player_view: dict[str, object],
    *,
    eligible_player_ids: list[PlayerId] | None = None,
) -> list[dict[str, str]]:
    """Build the turn instructions and the state visible to the player."""
    visible_state = {
        "player_id": player_view["player_id"],
        "role": player_view["role"],
        "public_history": player_view["public_history"],
    }
    if player_view["role"] == "non-impostor":
        visible_state["secret_word"] = player_view["secret_word"]

    if turn == Turn.VOTING:
        if not eligible_player_ids:
            raise ValueError("A voting turn requires at least one eligible player ID.")
        visible_state["eligible_player_ids"] = [
            player_id.value for player_id in eligible_player_ids
        ]

    rules = (PROMPTS_DIR / "general_rules_prompt.txt").read_text(encoding="utf-8").strip()
    instruction = (PROMPTS_DIR / TURN_PROMPTS[turn]).read_text(encoding="utf-8").strip()
    game_state = json.dumps(visible_state, ensure_ascii=False)
    return [
        {"role": "system", "content": rules},
        {"role": "user", "content": f"Current game state:\n{game_state}\n\n{instruction}"},
    ]


def build_judge_messages(
    secret_word: str, proposed_word: str
) -> list[dict[str, str]]:
    """Build the instructions and word pair for the semantic judge."""
    instructions = (PROMPTS_DIR / "judge_prompt.txt").read_text(
        encoding="utf-8"
    ).strip()
    word_pair = {
        "secret_word": secret_word,
        "proposed_word": proposed_word,
    }

    return [
        {"role": "system", "content": instructions},
        {"role": "user", "content": json.dumps(word_pair, ensure_ascii=False)},
    ]

