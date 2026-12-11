"""Verify whole games with scripted clients and no model calls."""

import json
import unittest
from dataclasses import asdict
from random import Random
from types import SimpleNamespace
from unittest.mock import call, patch

from ollama import ResponseError

from src.agents.models import Model
from src.agents.player import Player
from src.game.engine import run_game
from src.game.state import PlayerId, PublicWord
from src.game.validation import WordRejection, validate_word


PLAYER_MODELS = dict(zip(PlayerId, Model, strict=True))
WORDS = (
    ("oak", "elm", "fir"),
    ("mouse", "rabbit", "otter"),
    ("water", "wind", "rain"),
    ("pencil", "paper", "pen"),
    ("stone", "brick", "clay"),
)
IDENTIFY_IMPOSTOR = ["P2", "P1", "P1", "P1", "P1"]
MISS_IMPOSTOR = ["P2", "P3", "P2", "P2", "P2"]
ALL_TIED = ["P2", "P3", "P4", "P5", "P1"]


class ScriptedClient:
    def __init__(self, model, words, votes, guess):
        self.model = model
        self.words = iter(words)
        self.votes = iter(votes)
        self.guess = guess
        self.calls = []
        self.requests = []

    def generate(self, messages, *, output_model=None):
        _, _, state_and_instructions = messages[1]["content"].partition("Current game state:\n")
        state, _, instructions = state_and_instructions.partition("\n\n")
        view = json.loads(state)
        if output_model is not None:
            phase = "voting"
            text = json.dumps({"vote": next(self.votes)})
        elif "You have been identified" in instructions:
            phase = "guess"
            text = self.guess
        elif "The game has ended." in instructions:
            phase = "post_game_guess"
            text = self.guess
        else:
            phase = "speaking"
            text = next(self.words)
        self.calls.append((phase, view))
        self.requests.append(messages[1]["content"])
        if isinstance(text, Exception):
            raise text

        if self.model in (Model.LLAMA, Model.QWEN):
            return SimpleNamespace(
                message=SimpleNamespace(content=text),
                done_reason="stop",
                prompt_eval_count=10,
                eval_count=2,
            )
        if self.model == Model.CLAUDE:
            return SimpleNamespace(
                content=[SimpleNamespace(type="text", text=text)], usage=None, stop_reason="end_turn"
            )
        return SimpleNamespace(output_text=text, usage=None, status="completed")


def scripted_game(
    first_votes, *, runoff=None, guess="ice cream", speaking_overrides=None, seed=42,
    secret_word="ice cream",
):
    players = {}
    speaking_overrides = speaking_overrides or {}
    for index, (player_id, model) in enumerate(PLAYER_MODELS.items()):
        votes = [first_votes[index]]
        if runoff is not None:
            votes.append(runoff[index])
        client = ScriptedClient(model, speaking_overrides.get(player_id, WORDS[index]), votes, guess)
        players[player_id] = Player(model=model, client=client)
    result = run_game(players, secret_word, PlayerId.P1, Random(seed))
    return result, players


class RunGameTests(unittest.TestCase):
    def test_speaking_order_is_drawn_once_and_reused_in_all_rounds(self):
        order = Random(42).sample(list(PlayerId), k=5)
        result, _ = scripted_game(IDENTIFY_IMPOSTOR)

        self.assertEqual(result.status, "completed")
        self.assertEqual(result.speaking_order, order)
        saved = json.loads(json.dumps(asdict(result)))
        self.assertEqual(saved["speaking_order"], [player_id.value for player_id in order])
        self.assertNotIn("speaking_orders", saved)
        for round_number in range(1, 4):
            turns = [turn for turn in result.turns if turn["round"] == round_number]
            self.assertEqual([turn["player_id"] for turn in turns], order)
            self.assertEqual([turn["speaking_position"] for turn in turns], list(range(1, 6)))

        another_game, _ = scripted_game(IDENTIFY_IMPOSTOR, seed=43)
        self.assertNotEqual(another_game.speaking_order, order)

    def test_progress_reports_requests_and_durations_without_revealing_the_secret(self):
        with self.assertLogs("src.game.engine", level="INFO") as progress:
            result, _ = scripted_game(IDENTIFY_IMPOSTOR)

        self.assertEqual(result.status, "completed")
        lines = [record.getMessage() for record in progress.records]
        self.assertEqual(sum(line.endswith("started") for line in lines), 21)
        self.assertEqual(sum("response" in line and " in " in line for line in lines), 21)
        for label in ("Round 1/3, turn 1/5", "Vote 1", "Final guess"):
            self.assertTrue(any(label in line for line in lines), label)
        self.assertNotIn("ice cream", "\n".join(lines))

    def test_rejected_synonym_logs_the_proposal_and_matching_history_word(self):
        with self.assertLogs("src.game.engine", level="INFO") as progress:
            result, players = scripted_game(
                MISS_IMPOSTOR,
                speaking_overrides={
                    PlayerId.P1: ("Car", *WORDS[0][1:]),
                    PlayerId.P2: ("automobile", *WORDS[1]),
                },
            )

        self.assertEqual(result.status, "completed")
        turn = next(turn for turn in result.turns if turn["player_id"] == PlayerId.P2)
        attempt = turn["attempts"][0]
        self.assertEqual(attempt["raw_text"], "automobile")
        self.assertEqual(attempt["rejection_reason"], "repeated_synonym")
        self.assertEqual(attempt["matched_word"], "Car")
        messages = [record.getMessage() for record in progress.records]
        self.assertTrue(any(
            "attempt 1 rejected (repeated_synonym) | proposal: 'automobile' | matched word: 'Car'"
            in message for message in messages
        ))
        self.assertNotIn("matched word:", players[PlayerId.P2].client.requests[1])

    def test_derivation_rejection_is_logged_and_explained_on_retry(self):
        result, players = scripted_game(
            MISS_IMPOSTOR,
            speaking_overrides={
                PlayerId.P1: ("flexible", *WORDS[0][1:]),
                PlayerId.P2: ("flexibility", *WORDS[1]),
            },
        )

        self.assertEqual(result.status, "completed")
        turn = next(turn for turn in result.turns if turn["player_id"] == PlayerId.P2)
        attempt = turn["attempts"][0]
        self.assertEqual(attempt["rejection_reason"], "repeated_derivation")
        self.assertEqual(attempt["matched_word"], "flexible")
        self.assertEqual(turn["accepted_word"], WORDS[1][0])
        self.assertIn(
            'You proposed "flexibility". This word is directly related by derivation',
            players[PlayerId.P2].client.requests[1],
        )

    def test_speaking_retry_keeps_view_and_only_accepted_words_enter_history(self):
        result, players = scripted_game(
            MISS_IMPOSTOR,
            speaking_overrides={PlayerId.P2: ("  ice cream\n", "stones", *WORDS[1])},
        )
        self.assertEqual((result.status, result.winner), ("completed", "impostor"))
        self.assertEqual(len(result.turns), 15)
        first_turn = next(turn for turn in result.turns if turn["player_id"] == PlayerId.P2)
        self.assertEqual(
            [attempt["rejection_reason"] for attempt in first_turn["attempts"]],
            ["secret_word", "repeated_lemma", None],
        )
        self.assertEqual(
            [attempt["raw_text"] for attempt in first_turn["attempts"]],
            ["  ice cream\n", "stones", "mouse"],
        )
        self.assertEqual(first_turn["accepted_word"], "mouse")
        views = [view for phase, view in players[PlayerId.P2].client.calls if phase == "speaking"]
        self.assertEqual(views[:3], [views[0]] * 3)
        first, second, third = players[PlayerId.P2].client.requests[:3]
        self.assertTrue(second.endswith(first))
        self.assertTrue(second.startswith('You proposed "ice cream".'))
        self.assertIn("is the secret word", second)
        self.assertTrue(third.endswith(first))
        self.assertTrue(third.startswith('You proposed "stones".'))
        self.assertIn("inflected form of a word already used", third)
        self.assertNotIn("is the secret word", third.removesuffix(first))
        self.assertTrue(third.endswith("Output only that word or compound."))
        self.assertTrue(all("secret_word" not in view for _, view in players[PlayerId.P1].client.calls))
        logged_models = json.loads(json.dumps(asdict(result)))["players"]
        self.assertEqual(logged_models, {player_id.value: model.value for player_id, model in PLAYER_MODELS.items()})

    def test_impostor_receives_only_history_feedback_for_repeating_the_secret(self):
        result, players = scripted_game(
            MISS_IMPOSTOR,
            speaking_overrides={PlayerId.P1: ("ice cream", "ice cream", "elm", "fir")},
        )

        self.assertEqual(result.status, "completed")
        impostor_turns = [turn for turn in result.turns if turn["player_id"] == PlayerId.P1]
        self.assertEqual(impostor_turns[0]["accepted_word"], "ice cream")
        self.assertEqual(impostor_turns[1]["attempts"][0]["rejection_reason"], "repeated_word")
        _, initial, retry = players[PlayerId.P1].client.requests[:3]
        self.assertTrue(retry.endswith(initial))
        feedback = retry.removesuffix(initial)
        self.assertIn('You proposed "ice cream".', feedback)
        self.assertIn("has already been used", feedback)
        self.assertNotIn("secret word", feedback)

    def test_three_invalid_words_end_the_game(self):
        result, players = scripted_game(
            MISS_IMPOSTOR, speaking_overrides={PlayerId.P1: ("", "word123", "wo.rd")}
        )
        self.assertEqual(result.status, "incomplete")
        self.assertEqual(result.end_reason, "speaking_attempts_exhausted")
        self.assertIsNone(result.winner)
        self.assertEqual(len(players[PlayerId.P1].client.calls), 3)
        self.assertEqual(result.votes, [])

    def test_transient_request_error_shares_the_speaking_retry_budget(self):
        with patch("src.game.engine.sleep") as wait:
            result, players = scripted_game(
                MISS_IMPOSTOR,
                speaking_overrides={PlayerId.P1: (TimeoutError(), "inva!lid", *WORDS[0])},
            )

        self.assertEqual(result.status, "completed")
        turn = next(turn for turn in result.turns if turn["player_id"] == PlayerId.P1)
        self.assertEqual(
            [attempt["rejection_reason"] for attempt in turn["attempts"]],
            ["request_error", "invalid_format", None],
        )
        self.assertTrue(turn["attempts"][0]["retryable"])
        self.assertEqual(turn["attempts"][0]["error_type"], "TimeoutError")
        self.assertEqual(turn["attempts"][1]["raw_text"], "inva!lid")
        views = [view for phase, view in players[PlayerId.P1].client.calls if phase == "speaking"]
        self.assertEqual(views[:3], [views[0]] * 3)
        first, second, third = players[PlayerId.P1].client.requests[:3]
        self.assertEqual(first, second)
        self.assertIn("did not follow the required word format", third)
        wait.assert_called_once_with(1)

    def test_permanent_request_error_ends_the_turn_immediately(self):
        with patch("src.game.engine.sleep") as wait:
            result, _ = scripted_game(
                MISS_IMPOSTOR,
                speaking_overrides={
                    PlayerId.P4: (ResponseError("model not found", status_code=404),)
                },
            )

        self.assertEqual((result.status, result.end_reason), ("incomplete", "speaking_request_error"))
        [attempt] = result.turns[-1]["attempts"]
        self.assertEqual(attempt["http_status"], 404)
        self.assertFalse(attempt["retryable"])
        wait.assert_not_called()

    def test_three_transient_errors_end_the_turn_without_an_extra_request(self):
        with patch("src.game.engine.sleep") as wait:
            result, _ = scripted_game(
                MISS_IMPOSTOR,
                speaking_overrides={PlayerId.P1: (TimeoutError(),) * 3},
            )

        self.assertEqual((result.status, result.end_reason), ("incomplete", "speaking_request_error"))
        self.assertEqual(len(result.turns[-1]["attempts"]), 3)
        self.assertEqual(wait.call_args_list, [call(1), call(2)])

    def test_runoff_reveals_only_completed_first_round_votes_and_uses_tied_candidates(self):
        result, players = scripted_game(
            ["P2", "P1", "P1", "P2", "P3"], runoff=["P2", "P1", "P2", "P2", "P2"]
        )
        self.assertEqual(len(result.votes), 2)
        self.assertEqual(result.selected_player_id, PlayerId.P2)
        self.assertEqual(result.end_reason, "impostor_not_identified")
        for player_id, player in players.items():
            first, second = [view for phase, view in player.client.calls if phase == "voting"]
            self.assertEqual(set(second) - set(first), {"first_round_votes"})
            self.assertNotIn("first_round_votes", first)
            self.assertEqual(second["first_round_votes"], result.votes[0])
            self.assertEqual(first["public_history"], second["public_history"])
            self.assertEqual(
                second["eligible_player_ids"], [v for v in ("P1", "P2") if v != player_id]
            )
            self.assertNotIn("votes", second)

    def test_second_tie_ends_the_game_without_a_final_guess(self):
        result, _ = scripted_game(ALL_TIED, runoff=ALL_TIED)
        self.assertEqual((result.winner, result.end_reason), ("impostor", "tied_runoff"))
        self.assertIsNone(result.final_guess)
        self.assertTrue(result.post_game_guess["correct"])

    def test_post_game_guess_uses_only_other_players_words_and_never_changes_the_outcome(self):
        for guess, error in (("desk", None), (TimeoutError(), "request_error")):
            with self.subTest(guess=guess):
                result, players = scripted_game(MISS_IMPOSTOR, guess=guess)
                self.assertEqual(
                    (result.status, result.winner, result.end_reason),
                    ("completed", "impostor", "impostor_not_identified"),
                )
                self.assertIsNone(result.final_guess)
                self.assertEqual(result.post_game_guess["error"], error)
                self.assertIs(result.post_game_guess["correct"], None if error else False)
                views = [
                    view for phase, view in players[PlayerId.P1].client.calls
                    if phase == "post_game_guess"
                ]
                self.assertEqual(len(views), 1)
                self.assertEqual(set(views[0]), {"role", "player_id", "public_history"})
                self.assertEqual(len(views[0]["public_history"]), 12)
                self.assertTrue(all(entry["player_id"] != "P1" for entry in views[0]["public_history"]))

    def test_invalid_vote_has_no_retry_and_leaves_the_game_incomplete(self):
        result, players = scripted_game(["P1", *IDENTIFY_IMPOSTOR[1:]])
        self.assertEqual((result.status, result.end_reason), ("incomplete", "invalid_vote"))
        self.assertIsNone(result.winner)
        self.assertIsNone(result.post_game_guess)
        self.assertEqual([phase for phase, _ in players[PlayerId.P1].client.calls].count("voting"), 1)
        self.assertEqual(result.vote_attempts[0]["error"], "invalid_vote")

    def test_final_guess_ignores_case_and_padding_and_preserves_compound_separators(self):
        for guess, cleaned, winner in (
            ('  **"ICE CREAM"**!\n', "ICE CREAM", "impostor"),
            ("ice creams", "ice creams", "impostor"),
            ('"ice-cream".', "ice-cream", "non-impostors"),
            ("ice-creams", "ice-creams", "non-impostors"),
            ("[ice  cream]", "ice  cream", "non-impostors"),
        ):
            with self.subTest(guess=guess):
                result, players = scripted_game(IDENTIFY_IMPOSTOR, guess=guess)
                self.assertEqual((result.status, result.winner), ("completed", winner))
                self.assertEqual(result.final_guess["raw_text"], guess)
                self.assertEqual(result.final_guess["word"], cleaned)
                self.assertEqual(result.final_guess["correct"], winner == "impostor")
                views = [view for phase, view in players[PlayerId.P1].client.calls if phase == "guess"]
                self.assertEqual(len(views), 1)
                self.assertNotIn("secret_word", views[0])
                self.assertEqual(len(views[0]["public_history"]), 12)
                self.assertTrue(
                    all(entry["player_id"] != "P1" for entry in views[0]["public_history"])
                )

    def test_final_guess_accepts_noun_number_but_not_other_inflections_or_synonyms(self):
        for secret, guess, correct in (
            ("car", "cars", True),
            ("geese", "goose", True),
            ("run", "ran", False),
            ("car", "automobile", False),
        ):
            with self.subTest(secret=secret, guess=guess):
                result, _ = scripted_game(IDENTIFY_IMPOSTOR, secret_word=secret, guess=guess)
                self.assertEqual(result.status, "completed")
                self.assertEqual(result.final_guess["correct"], correct)
                self.assertEqual(result.winner, "impostor" if correct else "non-impostors")


class LexicalValidationTests(unittest.TestCase):
    def test_direct_derivations_apply_to_history_and_to_non_impostor_secrets(self):
        for earlier, proposal in (("flexible", "flexibility"), ("flexibility", "flexible")):
            with self.subTest(earlier=earlier, proposal=proposal):
                history = [PublicWord(player_id=PlayerId.P1, word=earlier)]
                for is_impostor in (False, True):
                    self.assertEqual(
                        validate_word(proposal, "desk", history, is_impostor=is_impostor),
                        WordRejection("repeated_derivation", earlier),
                    )
                self.assertEqual(
                    validate_word(proposal, earlier, [], is_impostor=False),
                    WordRejection("secret_word_derivation", earlier),
                )
                self.assertIsNone(validate_word(proposal, earlier, [], is_impostor=True))
        self.assertIsNone(validate_word("stretch", "flexibility", [], is_impostor=False))

    def test_speaking_keeps_original_response_and_adds_cleaned_word_to_history(self):
        response = '  **["Canopy"]**!\n'
        result, _ = scripted_game(
            MISS_IMPOSTOR, speaking_overrides={PlayerId.P1: (response, *WORDS[0][1:])}
        )

        self.assertEqual(result.status, "completed")
        first_turn, next_turn = result.turns[:2]
        self.assertEqual(first_turn["attempts"][0]["raw_text"], response)
        self.assertEqual(first_turn["accepted_word"], "Canopy")
        self.assertEqual(next_turn["public_history"][0]["word"], "Canopy")

    def test_outer_cleanup_preserves_internal_spelling_and_word_checks(self):
        for proposal, expected in (
            ("[ice-cold]!", None),
            ("“o'clock”", None),
            ("+-✨", WordRejection("invalid_format")),
            ("ca!nopy", WordRejection("invalid_format")),
            ("[ice--cold]", WordRejection("invalid_compound")),
            ('"car".', WordRejection("secret_word", "car")),
        ):
            with self.subTest(proposal=proposal):
                self.assertEqual(validate_word(proposal, "car", [], is_impostor=False), expected)

    def test_synonym_matching_prioritises_noun_senses(self):
        for earlier, proposal, matches in (
            ("Cover", "Handle", False),
            ("Fog", "Cloud", False),
            ("Sunshine", "Sun", True),
            ("Sunshine", "Sunlight", True),
            ("obscure", "befog", True),
        ):
            with self.subTest(earlier=earlier, proposal=proposal):
                history = [PublicWord(player_id=PlayerId.P1, word=earlier)]
                self.assertEqual(
                    validate_word(proposal, "desk", history, is_impostor=True),
                    WordRejection("repeated_synonym", earlier) if matches else None,
                )
                self.assertEqual(
                    validate_word(proposal, earlier, [], is_impostor=False),
                    WordRejection("secret_word_synonym", earlier) if matches else None,
                )

    def test_only_non_impostors_are_checked_against_the_secret(self):
        cases = (
            ("car", "CAR", "secret_word"),
            ("mouse", "mice", "secret_word_inflection"),
            ("car", "automobile", "secret_word_synonym"),
        )
        for secret, proposal, reason in cases:
            with self.subTest(secret=secret, proposal=proposal):
                self.assertEqual(
                    validate_word(proposal, secret, [], is_impostor=False),
                    WordRejection(reason, secret),
                )
                self.assertIsNone(validate_word(proposal, secret, [], is_impostor=True))

    def test_both_roles_are_checked_against_the_history(self):
        history = [
            PublicWord(player_id=PlayerId.P1, word="car"),
            PublicWord(player_id=PlayerId.P2, word="mouse"),
        ]
        for is_impostor in (True, False):
            for proposal, reason in (
                ("Car", WordRejection("repeated_word", "car")),
                ("mice", WordRejection("repeated_lemma", "mouse")),
                ("automobile", WordRejection("repeated_synonym", "car")),
                ("rat", None),
            ):
                with self.subTest(is_impostor=is_impostor, proposal=proposal):
                    self.assertEqual(
                        validate_word(proposal, "desk", history, is_impostor=is_impostor), reason
                    )
