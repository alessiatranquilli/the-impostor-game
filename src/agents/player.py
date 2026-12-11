"""Read player responses and metrics from the provider clients."""

import logging
from dataclasses import dataclass
from time import perf_counter
from typing import Any, Protocol

import httpx
import httpx2
from anthropic import APIConnectionError as AnthropicConnectionError
from openai import APIConnectionError as OpenAIConnectionError
from pydantic import BaseModel, ValidationError

from .models import Model

thinking_logger = logging.getLogger(f"{__name__}.thinking")

class ModelClient(Protocol):
    def generate(
        self, messages: list[dict[str, str]], *, output_model: type[BaseModel] | None = None
    ) -> Any: ...

@dataclass
class Player:
    model: Model
    client: ModelClient

@dataclass
class PlayerReply:
    raw_text: str
    elapsed_seconds: float
    usage: dict[str, object] | None = None
    stop_reason: str | None = None
    error: str | None = None
    error_type: str | None = None
    http_status: int | None = None
    retryable: bool = False
    thinking_text: str | None = None


def get_thinking_text(model: Model, response: Any) -> str:
    """Read the thinking text or summary exposed by the provider."""
    if model == Model.GPT:
        parts = [
            item.text
            for block in getattr(response, "output", None) or []
            if block.type == "reasoning"
            for item in block.summary or []
        ]
    elif model == Model.GEMINI:
        parts = [
            item.text
            for step in getattr(response, "steps", None) or []
            if step.type == "thought"
            for item in step.summary or []
            if item.type == "text"
        ]
    elif model == Model.CLAUDE:
        parts = [block.thinking for block in response.content if block.type == "thinking"]
    else:
        parts = [getattr(response.message, "thinking", None)]
    return "\n".join(text.strip() for text in parts if text and text.strip())


def request_player(
    client: ModelClient,
    model: Model,
    messages: list[dict[str, str]],
    *,
    output_model: type[BaseModel] | None = None,
) -> PlayerReply:
    """Make one request and keep the text and provider metadata for the log."""
    started = perf_counter()
    try:
        response = client.generate(messages, output_model=output_model)
    except ValidationError:
        return PlayerReply("", perf_counter() - started, error="invalid_structured_output")
    except Exception as error:
        code = getattr(error, "code", None)
        status = getattr(error, "status_code", None)
        if not isinstance(status, int):
            status = code if isinstance(code, int) else None
        if status is None:
            retryable = isinstance(
                error,
                (
                    ConnectionError,
                    TimeoutError,
                    httpx.NetworkError,
                    httpx.TimeoutException,
                    httpx.RemoteProtocolError,
                    httpx2.NetworkError,
                    httpx2.TimeoutException,
                    httpx2.RemoteProtocolError,
                    OpenAIConnectionError,
                    AnthropicConnectionError,
                ),
            )
        else:
            retryable = code != "insufficient_quota" and (
                status in (408, 429) or 500 <= status < 600
            )
        return PlayerReply(
            "",
            perf_counter() - started,
            error="request_error",
            error_type=type(error).__name__,
            http_status=status,
            retryable=retryable,
        )

    elapsed = perf_counter() - started
    thinking = get_thinking_text(model, response) or None
    if thinking:
        label = "Thinking" if model in (Model.LLAMA, Model.QWEN) else "Thinking summary"
        thinking_logger.info("%s | %s\n%s", model, label, thinking)

    if model in (Model.LLAMA, Model.QWEN):
        return PlayerReply(
            raw_text=response.message.content or "",
            elapsed_seconds=elapsed,
            usage={"input_tokens": response.prompt_eval_count, "output_tokens": response.eval_count},
            stop_reason=response.done_reason,
            error="incomplete_response" if response.done_reason == "length" else None,
            thinking_text=thinking,
        )

    usage = response.usage.model_dump(mode="json", exclude_none=True) if response.usage else None
    if model == Model.CLAUDE:
        return PlayerReply(
            raw_text="".join(block.text for block in response.content if block.type == "text"),
            elapsed_seconds=elapsed,
            usage=usage,
            stop_reason=response.stop_reason,
            error="incomplete_response" if response.stop_reason == "max_tokens" else None,
            thinking_text=thinking,
        )

    return PlayerReply(
        raw_text=response.output_text or "",
        elapsed_seconds=elapsed,
        usage=usage,
        stop_reason=response.status,
        error="incomplete_response" if response.status not in (None, "completed") else None,
        thinking_text=thinking,
    )
