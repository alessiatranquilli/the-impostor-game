"""Shared Ollama client module for local players and the semantic judge."""

from ollama import chat
from pydantic import BaseModel

class OllamaClient:
    def __init__(self, model: str, *, think: bool | None = None, temperature: float | None = None):
        self.model = model
        self.think = think
        self.options = {"temperature": temperature} if temperature is not None else None

    def generate(
        self, messages: list[dict[str, str]], *, output_model: type[BaseModel] | None = None
    ):
        if output_model is None:
            return chat(
                model=self.model,
                messages=messages,
                think=self.think,
                options=self.options,
            )

        return chat(
            model=self.model,
            messages=messages,
            format=output_model.model_json_schema(),
            think=self.think,
            options=self.options,
        )
