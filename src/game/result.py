"""Result and event log for a single game."""

from dataclasses import dataclass, field

from ..agents.models import Model
from .state import PlayerId


@dataclass
class GameResult:
    """Record the configuration, outcome and events of a game."""

    secret_word: str
    impostor_id: PlayerId
    players: dict[PlayerId, Model]
    speaking_order: list[PlayerId]

    status: str
    winner: str | None
    end_reason: str

    turns: list[dict[str, object]] = field(default_factory=list)
    votes: list[dict[PlayerId, PlayerId]] = field(default_factory=list)
    vote_attempts: list[dict[str, object]] = field(default_factory=list)
    selected_player_id: PlayerId | None = None
    final_guess: dict[str, object] | None = None
    post_game_guess: dict[str, object] | None = None
