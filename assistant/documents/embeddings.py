"""Turn text into vectors (embeddings).

An embedding is a list of numbers that captures the meaning of a text. Texts
with similar meaning get similar numbers, which is how we find the chunks that
answer a question, even when they use different words.

Two backends:
- "sentence-transformers" (default): a small model (all-MiniLM-L6-v2, ~90 MB)
  that runs on the CPU, so the GPU stays free for the chat model.
- "ollama": uses an Ollama embedding model such as nomic-embed-text.
"""

import logging
from functools import lru_cache
from typing import Protocol

from assistant.config import Settings, get_settings
from assistant.errors import DocumentError

log = logging.getLogger(__name__)


class Embedder(Protocol):
    """What the rest of the app needs from an embedding model."""

    name: str  # identifies the model; vectors from different models never mix

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """One vector per text."""
        ...

    def embed_query(self, text: str) -> list[float]:
        """The vector of one question."""
        ...


class SentenceTransformerEmbedder:
    """Embeddings from a sentence-transformers model, running inside this program."""

    def __init__(self, model_name: str, device: str = "cpu") -> None:
        """Load the model (downloaded once, the first time, then read from disk)."""
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:
            raise DocumentError(
                "The sentence-transformers package is not installed. Run the setup script again, "
                "or set ASSISTANT_EMBEDDING_BACKEND=ollama in .env."
            ) from exc
        log.info("Loading embedding model %s on %s (the first time it is downloaded once)", model_name, device)
        self.name = f"sentence-transformers:{model_name}"
        self._model = SentenceTransformer(model_name, device=device)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """One vector per text, scaled to length 1 so cosine distance works well."""
        if not texts:
            return []
        vectors = self._model.encode(
            texts, batch_size=32, normalize_embeddings=True, show_progress_bar=False, convert_to_numpy=True
        )
        return vectors.tolist()

    def embed_query(self, text: str) -> list[float]:
        """The vector of one question."""
        return self.embed_documents([text])[0]


class OllamaEmbedder:
    """Embeddings from an Ollama model (for example nomic-embed-text)."""

    def __init__(self, settings: Settings) -> None:
        """Remember which Ollama model to use and how to reach Ollama."""
        import ollama

        self._model = settings.ollama_embedding_model
        self.name = f"ollama:{self._model}"
        self._client = ollama.Client(host=settings.ollama_host, timeout=settings.llm_timeout)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """One vector per text, asked from Ollama in batches of 32."""
        vectors: list[list[float]] = []
        for start in range(0, len(texts), 32):
            batch = texts[start : start + 32]
            try:
                response = self._client.embed(model=self._model, input=batch)
            except Exception as exc:
                raise DocumentError(
                    f"Could not create embeddings with the Ollama model '{self._model}'. "
                    f"Is Ollama running, and did you run 'ollama pull {self._model}'? ({exc})"
                ) from exc
            vectors.extend([float(x) for x in vector] for vector in response.embeddings)
        return vectors

    def embed_query(self, text: str) -> list[float]:
        """The vector of one question."""
        return self.embed_documents([text])[0]


@lru_cache(maxsize=1)
def get_embedder() -> Embedder:
    """The embedder chosen in the settings (loaded once)."""
    settings = get_settings()
    if settings.embedding_backend == "ollama":
        return OllamaEmbedder(settings)
    return SentenceTransformerEmbedder(settings.embedding_model, settings.embedding_device)
