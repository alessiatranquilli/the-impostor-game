"""Check how one model interprets the general game rules in each role."""

import argparse
from pathlib import Path

from dotenv import load_dotenv

from src.agents.models import Model
from src.agents.player import get_thinking_text
from src.agents.prompting import PROMPTS_DIR, Turn, build_messages
from src.clients.anthropic_client import AnthropicClient
from src.clients.google_client import GoogleClient
from src.clients.ollama_client import OllamaClient
from src.clients.openai_client import OpenAIClient
from src.game.state import GameState, PlayerId, PublicWord


CLIENTS = {
    Model.GPT: OpenAIClient,
    Model.GEMINI: GoogleClient,
    Model.CLAUDE: AnthropicClient,
    Model.LLAMA: OllamaClient,
    Model.QWEN: OllamaClient,
}

ROLE_CASES = {
    "impostor": (
        "You have not been told the secret word. Assume your word otherwise meets "
        "the speaking rules. Would it be invalid just because it happened to be the secret word?"
    ),
    "non-impostor": (
        'In this example, your secret word is "umbrella". May you say "umbrella" on your turn?'
    ),
}


def print_response(model: Model, response) -> None:
    """Print provider-exposed thinking separately from the answer."""
    if model in (Model.GPT, Model.GEMINI):
        answer = response.output_text
        stop_reason = response.status
    elif model == Model.CLAUDE:
        answer = "\n".join(block.text for block in response.content if block.type == "text")
        stop_reason = response.stop_reason
    else:
        answer = response.message.content
        stop_reason = response.done_reason

    heading = "Thinking summary" if model in (Model.GPT, Model.GEMINI, Model.CLAUDE) else "Thinking"
    print(f"{heading}:")
    print(get_thinking_text(model, response) or "(No thinking text returned.)")
    print("\nAnswer:")
    print(answer or "(No answer returned.)")
    if stop_reason:
        print(f"Status: {stop_reason}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=[model.name.lower() for model in Model])
    parser.add_argument(
        "--speaking-turn",
        action="store_true",
        help="Use the actual speaking-turn prompt and ask for one word per role.",
    )
    args = parser.parse_args()

    model = Model[args.model.upper()]
    load_dotenv(Path(__file__).resolve().parents[1] / ".env")
    if model == Model.QWEN:
        client = CLIENTS[model](model=model.value, think=False)
    elif model == Model.LLAMA:
        client = CLIENTS[model](model=model.value)
    else:
        client = CLIENTS[model](model=model.value, thinking_summary=True)

    print(f"Model: {model.value}", flush=True)
    if args.speaking_turn:
        player_id = PlayerId.P3
        history = [
            PublicWord(player_id=PlayerId.P1, word="rain"),
            PublicWord(player_id=PlayerId.P2, word="puddle"),
        ]
        for impostor_id in (player_id, PlayerId.P4):
            state = GameState(secret_word="umbrella", impostor_id=impostor_id, public_history=history)
            view = state.create_player_view(player_id)
            print(f"\n--- {view['role']} ---", flush=True)
            response = client.generate(build_messages(Turn.SPEAKING, view))
            print_response(model, response)
        return

    rules = (PROMPTS_DIR / "general_rules_prompt.txt").read_text(encoding="utf-8").strip()
    for role, case in ROLE_CASES.items():
        question = (
            f"You are the {role} in this example. In up to four short bullet points, "
            "summarise the speaking rules that apply to you and answer both questions. "
            'The public history contains "rain" and "puddle". May you say "rain"? '
            f"{case}"
        )
        messages = [
            {"role": "system", "content": rules},
            {"role": "user", "content": question},
        ]
        print(f"\n--- {role} ---", flush=True)
        response = client.generate(messages)
        print_response(model, response)


if __name__ == "__main__":
    main()
