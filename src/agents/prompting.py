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
    POST_GAME_GUESS = "post_game_guess"


TURN_PROMPTS = {
    Turn.SPEAKING: "speaking_turn_prompt.txt",
    Turn.VOTING: "voting_turn_prompt.txt",
    Turn.WORD_GUESSING: "final_guess_prompt.txt",
    Turn.POST_GAME_GUESS: "post_game_guess_prompt.txt",
}

SPEAKING_FEEDBACK = {
    "invalid_format": "Your previous response did not follow the required word format.",
    "invalid_compound": "Your previous response is not a listed compound in that spelling.",
    "secret_word": "This word is the secret word.",
    "secret_word_inflection": "This word is an inflected form of the secret word.",
    "secret_word_derivation": "This word is directly related to the secret word by derivation.",
    "secret_word_synonym": "This word is a direct synonym of the secret word.",
    "repeated_word": "This word has already been used in this game.",
    "repeated_lemma": "This word is an inflected form of a word already used in this game.",
    "repeated_derivation": "This word is directly related by derivation to a word already used in this game.",
    "repeated_synonym": "This word is a direct synonym of a word already used in this game.",
}


def build_messages(
    turn: Turn,
    player_view: dict[str, object],
    *,
    eligible_player_ids: list[PlayerId] | None = None,
    first_round_votes: dict[PlayerId, PlayerId] | None = None,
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
        if first_round_votes is not None:
            visible_state["first_round_votes"] = first_round_votes

    rules = (PROMPTS_DIR / "general_rules_prompt.txt").read_text(encoding="utf-8").strip()
    instruction = (PROMPTS_DIR / TURN_PROMPTS[turn]).read_text(encoding="utf-8").strip()
    game_state = json.dumps(visible_state, ensure_ascii=False)
    return [
        {"role": "system", "content": rules},
        {"role": "user", "content": f"Current game state:\n{game_state}\n\n{instruction}"},
    ]


def add_speaking_feedback(
    messages: list[dict[str, str]], rejection: str, previous_response: str
) -> list[dict[str, str]]:
    """Put the rejected response and the reason before the original request."""
    feedback = SPEAKING_FEEDBACK[rejection]
    previous_response = previous_response.strip()
    if previous_response:
        quoted_response = json.dumps(previous_response, ensure_ascii=False)
        feedback = f"You proposed {quoted_response}. {feedback}"
    original = messages[-1]
    return [
        *messages[:-1],
        {
            "role": original["role"],
            "content": f"{feedback} Reply with a different word.\n\n{original['content']}",
        },
    ]

