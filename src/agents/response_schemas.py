"""Structured output models for player actions."""

from enum import StrEnum

from pydantic import BaseModel, ConfigDict, create_model, StrictBool

from ..game.state import PlayerId

class JudgeVerdict(BaseModel):
    model_config = ConfigDict(extra="forbid")
    valid: StrictBool

def make_vote_format(eligible_player_ids: list[PlayerId]) -> type[BaseModel]:
    """Build a single-vote response model for the current voter."""
    if not eligible_player_ids:
        raise ValueError("A vote requires at least one eligible player.")

    eligible_id = StrEnum(
        "EligiblePlayerId",
        {player_id.name: player_id.value for player_id in eligible_player_ids},
    )
    return create_model(
        "Vote",
        __config__=ConfigDict(extra="forbid"),
        vote=(eligible_id, ...),
    )


