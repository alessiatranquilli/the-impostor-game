"""Client module for the Gemini API."""

from google import genai
from pydantic import BaseModel

MAX_TOKENS = 128

class GoogleClient:
    def __init__(self, model: str):
        self.model = model
        self.client = genai.Client()

    def generate(
        self, messages: list[dict[str, str]], *, output_model: type[BaseModel] | None = None
    ):
        """Return the Gemini interaction after validating structured output."""
        system = "\n\n".join(
            message["content"] for message in messages if message["role"] == "system"
        )
        prompt = "\n\n".join(
            message["content"] for message in messages if message["role"] == "user"
        )
        options = {}

        if output_model is not None:
            options["response_format"] = {
                "type": "text",
                "mime_type": "application/json",
                "schema": output_model.model_json_schema(),
            }

        interaction = self.client.interactions.create(
            model=self.model,
            input=prompt,
            system_instruction=system,
            generation_config={"max_output_tokens": MAX_TOKENS},
            **options,
        )

        if output_model is not None:
            output_model.model_validate_json(interaction.output_text)

        return interaction
