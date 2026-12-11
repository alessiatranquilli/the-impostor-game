"""Play one complete game with configured model clients."""

import logging
from dataclasses import asdict
from random import Random
from time import sleep

from ..agents.player import Player, request_player
from ..agents.prompting import SPEAKING_FEEDBACK, Turn, add_speaking_feedback, build_messages
from ..agents.response_schemas import make_vote_format
from .result import GameResult
from .state import GameState, PlayerId, PublicWord
from .validation import clean_spoken_word, is_correct_guess, validate_word
from .voting import count_votes, create_vote_list, leading_candidates


logger = logging.getLogger(__name__)


def run_game(
    players: dict[PlayerId, Player],
    secret_word: str,
    impostor_id: PlayerId,
    rng: Random,
) -> GameResult:
    """Run the speaking rounds, voting and any final guess."""
    if set(players) != set(PlayerId):
        raise ValueError("A game requires players P1 to P5 exactly once.")
    if impostor_id not in players:
        raise ValueError("The impostor must be one of the players.")
    if not secret_word.strip():
        raise ValueError("The secret word must be a non-empty string.")

    state = GameState(secret_word=secret_word, impostor_id=impostor_id)

    player_ids = list(players)
    speaking_order = rng.sample(player_ids, k=len(player_ids))

    result = GameResult(
        secret_word=secret_word,
        impostor_id=impostor_id,
        players={player_id: player.model for player_id, player in players.items()},
        speaking_order=speaking_order,
        status="incomplete",
        winner=None,
        end_reason="",
    )

    for round_number in range(1, 4):
        for position, player_id in enumerate(speaking_order, start=1):
            player = players[player_id]
            turn: dict[str, object] = {
                "player_id": player_id,
                "model": player.model,
                "round": round_number,
                "speaking_position": position,
            }
            result.turns.append(turn)
            error = _play_speaking_turn(state, player_id, player, turn)
            if error is not None:
                result.end_reason = error
                return result

    candidates = None
    for voting_round in (1, 2):
        error = _collect_votes(state, result, players, voting_round, candidates)
        if error is not None:
            result.end_reason = error
            return result
        candidates = leading_candidates(count_votes(list(result.votes[-1].values())))
        if len(candidates) == 1:
            result.selected_player_id = candidates[0]
            break

    impostor = players[impostor_id]
    if result.selected_player_id == impostor_id:
        return _play_final_guess(state, result, impostor)

    reason = "tied_runoff" if result.selected_player_id is None else "impostor_not_identified"
    _complete_game(result, "impostor", reason)
    result.post_game_guess = _request_guess(state, impostor, Turn.POST_GAME_GUESS)
    return result


def _play_speaking_turn(
    state: GameState,
    player_id: PlayerId,
    player: Player,
    turn: dict[str, object],
) -> str | None:
    view = state.create_player_view(player_id)
    original_messages = build_messages(Turn.SPEAKING, view)
    messages = original_messages
    attempts: list[dict[str, object]] = []
    turn.update(
        role=view["role"],
        public_history=view["public_history"],
        attempts=attempts,
        accepted_word=None,
    )
    is_impostor = player_id == state.impostor_id
    label = (
        f"Round {turn['round']}/3, turn {turn['speaking_position']}/5 | "
        f"{player_id} ({player.model})"
    )
    max_attempts = 3
    for attempt_number in range(1, max_attempts + 1):
        logger.info("%s | attempt %d/%d started", label, attempt_number, max_attempts)
        reply = request_player(player.client, player.model, messages)
        logger.info(
            "%s | %s in %.1fs", label, reply.error or "response received", reply.elapsed_seconds
        )
        attempt = {"attempt": attempt_number, **asdict(reply), "matched_word": None}
        attempts.append(attempt)

        if reply.error == "request_error":
            attempt["rejection_reason"] = reply.error
            if not reply.retryable or attempt_number == max_attempts:
                return "speaking_request_error"
            logger.info("%s | retry in %ds", label, attempt_number)
            sleep(attempt_number)
            continue

        reason = reply.error
        matched_word = None
        if reason is None:
            rejection = validate_word(
                reply.raw_text, state.secret_word, state.public_history, is_impostor=is_impostor
            )
            if rejection is not None:
                reason = rejection.reason
                matched_word = rejection.matched_word

        attempt["rejection_reason"] = reason
        attempt["matched_word"] = matched_word
        if reason is None:
            word = clean_spoken_word(reply.raw_text)
            state.public_history.append(PublicWord(player_id=player_id, word=word))
            turn["accepted_word"] = word
            return None
        match_details = f" | matched word: {matched_word!r}" if matched_word is not None else ""
        logger.info(
            "%s | attempt %d rejected (%s) | proposal: %r%s",
            label, attempt_number, reason, reply.raw_text, match_details,
        )
        if reason in SPEAKING_FEEDBACK:
            messages = add_speaking_feedback(original_messages, reason, reply.raw_text)

    return "speaking_attempts_exhausted"


def _collect_votes(
    state: GameState,
    result: GameResult,
    players: dict[PlayerId, Player],
    voting_round: int,
    candidates: list[PlayerId] | None,
) -> str | None:
    first_round_votes = result.votes[0] if voting_round == 2 else None
    round_votes: dict[PlayerId, PlayerId] = {}
    result.votes.append(round_votes)
    for voter, player in players.items():
        eligible = create_vote_list(voter, candidates)
        messages = build_messages(
            Turn.VOTING,
            state.create_player_view(voter),
            eligible_player_ids=eligible,
            first_round_votes=first_round_votes,
        )
        vote_format = make_vote_format(eligible)
        label = f"Vote {voting_round} | {voter} ({player.model})"
        logger.info("%s | request started", label)
        reply = request_player(player.client, player.model, messages, output_model=vote_format)
        logger.info(
            "%s | %s in %.1fs", label, reply.error or "response received", reply.elapsed_seconds
        )
        attempt = {
            "voting_round": voting_round,
            "player_id": voter,
            "eligible_player_ids": eligible,
            "vote": None,
            **asdict(reply)
        }
        result.vote_attempts.append(attempt)

        if reply.error is not None:
            return "vote_request_error" if reply.error == "request_error" else "invalid_vote"
        try:
            vote = PlayerId(vote_format.model_validate_json(reply.raw_text).vote)
        except ValueError:
            attempt["error"] = "invalid_vote"
            return "invalid_vote"
        round_votes[voter] = vote
        attempt["vote"] = vote
    return None


def _request_guess(state: GameState, player: Player, turn: Turn) -> dict[str, object]:
    view = state.create_player_view(state.impostor_id)
    view["public_history"] = [
        {"player_id": entry.player_id, "word": entry.word}
        for entry in state.public_history
        if entry.player_id != state.impostor_id
    ]
    messages = build_messages(turn, view)
    phase = "Final guess" if turn == Turn.WORD_GUESSING else "Post-game guess"
    label = f"{phase} | {state.impostor_id} ({player.model})"
    logger.info("%s | request started", label)
    reply = request_player(player.client, player.model, messages)
    logger.info("%s | %s in %.1fs", label, reply.error or "response received", reply.elapsed_seconds)
    guess = clean_spoken_word(reply.raw_text)
    correct = is_correct_guess(guess, state.secret_word) if reply.error is None else None
    return {"word": guess, "correct": correct, **asdict(reply)}


def _play_final_guess(
    state: GameState, result: GameResult, player: Player
) -> GameResult:
    result.final_guess = _request_guess(state, player, Turn.WORD_GUESSING)
    if result.final_guess["error"] is not None:
        result.end_reason = "final_guess_error"
        return result

    if result.final_guess["correct"]:
        return _complete_game(result, "impostor", "correct_guess")
    return _complete_game(result, "non-impostors", "incorrect_guess")


def _complete_game(result: GameResult, winner: str, reason: str) -> GameResult:
    result.status = "completed"
    result.winner = winner
    result.end_reason = reason
    return result

