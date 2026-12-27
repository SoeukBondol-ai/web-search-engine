"""Text generation with a local open-weight model served by Ollama (https://ollama.com)."""

from collections.abc import Sequence
from typing import Protocol

import httpx

from webdev_search.evaluation.environment import SEED
from webdev_search.rag.prompt import Message

DEFAULT_LLM = "qwen3:4b-instruct"
OLLAMA_URL = "http://127.0.0.1:11434"
OPTIONS = {"temperature": 0, "seed": SEED, "num_predict": 400, "num_ctx": 8192}


class GeneratorUnavailableError(RuntimeError):
    """The model server or the model is missing. The message says how to fix it."""


class Generator(Protocol):
    def __call__(self, messages: Sequence[Message]) -> str: ...


class OllamaGenerator:
    def __init__(self, model: str = DEFAULT_LLM) -> None:
        self.model = model
        self.client = httpx.Client(base_url=OLLAMA_URL, timeout=300)

    def __call__(self, messages: Sequence[Message]) -> str:
        body = {
            "model": self.model,
            "messages": list(messages),
            "stream": False,
            "options": OPTIONS,
        }
        try:
            response = self.client.post("/api/chat", json=body)
        except httpx.ConnectError as error:
            raise GeneratorUnavailableError(
                "Ollama is not running. Start `ollama serve`."
            ) from error
        if response.status_code == 404:
            raise GeneratorUnavailableError(f"Model missing. Run `ollama pull {self.model}`.")
        response.raise_for_status()
        return response.json()["message"]["content"].strip()

    def describe(self) -> dict[str, object]:
        """Model name, digest, size and settings, to save next to the answers."""
        models = self.client.get("/api/tags").json()["models"]
        entry = next((m for m in models if m["name"] == self.model), None)
        if entry is None:
            raise GeneratorUnavailableError(f"Model missing. Run `ollama pull {self.model}`.")
        return {
            "model": self.model,
            "digest": entry["digest"],
            "details": entry["details"],
            "options": OPTIONS,
            "ollama": self.client.get("/api/version").json()["version"],
        }
