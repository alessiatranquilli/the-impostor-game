"""Shared Ollama client module for local players and the semantic judge."""

from ollama import chat
from pydantic import BaseModel

MAX_TOKENS = 1024

class OllamaClient:
    def __init__(self, model: str, *, think: bool | None = None, temperature: float | None = None):
        self.model = model
        self.think = think
        self.options: dict[str, int | float] = {"num_predict": MAX_TOKENS}
        if temperature is not None:
            self.options["temperature"] = temperature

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
