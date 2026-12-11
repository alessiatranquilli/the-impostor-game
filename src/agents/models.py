from enum import StrEnum

class Model(StrEnum):
    GPT = "gpt-6-luna"
    GEMINI = "gemini-3.5-flash-lite"
    CLAUDE = "claude-haiku-5-5"
    LLAMA = "llama3.1:8b-instruct-q4_K_M"
    QWEN = "qwen3.5:9b-q4_K_M"
