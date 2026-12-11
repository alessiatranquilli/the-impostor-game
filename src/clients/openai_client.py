"""Client module for the OpenAI API."""

from openai import OpenAI
from pydantic import BaseModel

MAX_TOKENS = 1024

class OpenAIClient:
    def __init__(self, model: str, *, thinking_summary: bool = False):
        self.model = model
        self.client = OpenAI()
        self.reasoning = {"effort": "low"}
        if thinking_summary:
            self.reasoning["summary"] = "auto"

    def generate(
        self, messages: list[dict[str, str]], *, output_model: type[BaseModel] | None = None
    ):
        """Request plain text or parse a response using a Pydantic model."""
        if output_model is None:
            return self.client.responses.create(
                model=self.model, 
                reasoning=self.reasoning,
                input=messages,
                max_output_tokens=MAX_TOKENS
        )

        return self.client.responses.parse(
            model=self.model, 
            reasoning=self.reasoning,
            input=messages, 
            text_format=output_model,
            max_output_tokens=MAX_TOKENS
        )
