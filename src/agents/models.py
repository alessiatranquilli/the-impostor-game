from enum import StrEnum

class Model(StrEnum):
    GPT = "gpt-6-luna"
    GEMINI = "gemini-3.1-flash-lite"
    CLAUDE = "claude-haiku-5-5"
    LLAMA = "llama3.2:3b-instruct-q4_K_M"
    QWEN = "qwen3:4b-instruct-2507-q4_K_M"