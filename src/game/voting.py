"""Eligibility and vote counting for the two voting rounds."""

from collections import Counter

from .state import PlayerId


def create_vote_list(
    voter: PlayerId, candidates: list[PlayerId] | None = None
) -> list[PlayerId]:
    """Return all other players in the first vote or eligible tied players."""
    candidate_ids = list(PlayerId) if candidates is None else candidates
    return [player_id for player_id in candidate_ids if player_id != voter]


def count_votes(votes: list[PlayerId]) -> dict[PlayerId, int]:
    """Count the votes received by each candidate."""
    return dict(Counter(votes))


def leading_candidates(vote_counts: dict[PlayerId, int]) -> list[PlayerId]:
    """Return all candidates tied for first, in player ID order."""
    highest_count = max(vote_counts.values(), default=0)
    if highest_count == 0:
        return []

    return [
        player_id for player_id in PlayerId if vote_counts.get(player_id) == highest_count
    ]
