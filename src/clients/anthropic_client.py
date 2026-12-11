"""Client module for the Anthropic API."""

from anthropic import Anthropic
from pydantic import BaseModel

MAX_TOKENS = 1024


class AnthropicClient:
    def __init__(self, model: str, *, thinking_summary: bool = False):
        self.model = model
        self.client = Anthropic()
        self.thinking = {
            "type": "adaptive",
            "display": "summarized" if thinking_summary else "omitted",
        }

    def generate(
        self, messages: list[dict[str, str]], *, output_model: type[BaseModel] | None = None
    ):
        """Request plain text or parse a response using a Pydantic model."""
        system = "\n\n".join(
            message["content"] for message in messages if message["role"] == "system"
        )
        conversation = [message for message in messages if message["role"] != "system"]

        if output_model is None:
            return self.client.messages.create(
                model=self.model,
                max_tokens=MAX_TOKENS,
                system=system,
                messages=conversation,
                thinking=self.thinking,
                output_config={"effort": "low"},
            )

        return self.client.messages.parse(
            model=self.model,
            max_tokens=MAX_TOKENS,
            system=system,
            messages=conversation,
            thinking=self.thinking,
            output_config={"effort": "low"},
            output_format=output_model,
        )
