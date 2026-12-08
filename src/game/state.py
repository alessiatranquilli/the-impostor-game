"""State and player views for a single game."""

from dataclasses import dataclass, field
from enum import StrEnum
from pydantic import BaseModel

class PlayerId(StrEnum):
    P1 = "P1"
    P2 = "P2"
    P3 = "P3"
    P4 = "P4"
    P5 = "P5"

class PublicWord(BaseModel):
    player_id: PlayerId
    word: str

@dataclass
class GameState:
    """Keep the secret, impostor and accepted words in speaking order."""

    secret_word: str
    impostor_id: PlayerId
    public_history: list[PublicWord] = field(default_factory=list)

    def create_player_view(self, player_id: PlayerId) -> dict[str, object]:
        """Return the public history and the player's private information."""
        is_impostor = player_id == self.impostor_id

        public_history = []
        for entry in self.public_history:
            public_history.append({
                "player_id": entry.player_id,
                "word": entry.word,
            })

        view = {
            "player_id": player_id,
            "role": "impostor" if is_impostor else "non-impostor",
            "public_history": public_history
        }
        if not is_impostor:
            view["secret_word"] = self.secret_word

        return view

