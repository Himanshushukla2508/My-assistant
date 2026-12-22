"""Store chunk vectors in Chroma and find the ones closest to a question.

Chroma is a small vector database that saves its data in a folder
(data/chroma). Each embedding model gets its own collection, so changing the
model never mixes incompatible vectors (re-index after changing it).
"""

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from assistant.errors import DocumentError


@dataclass
class Hit:
    """One chunk found by a search."""

    text: str
    document_id: int
    filename: str
    page: int
    distance: float  # smaller = closer in meaning


class VectorStore:
    """A Chroma collection holding one record per chunk: id, vector, text, page info."""

    def __init__(self, path: Path, embedder_name: str) -> None:
        """Open (or create) the collection that belongs to this embedding model."""
        import chromadb
        from chromadb.config import Settings as ChromaSettings

        path.mkdir(parents=True, exist_ok=True)
        self._client = chromadb.PersistentClient(
            path=str(path), settings=ChromaSettings(anonymized_telemetry=False)
        )
        # Collection names must be short and simple, so we use a hash of the model name.
        self._name = "docs_" + hashlib.sha1(embedder_name.encode("utf-8")).hexdigest()[:16]
        self._embedder_name = embedder_name
        self.collection = self._open()

    def _open(self) -> Any:
        """Get the collection, creating it the first time. Distances are cosine distances."""
        return self._client.get_or_create_collection(
            name=self._name,
            metadata={"hnsw:space": "cosine", "embedder": self._embedder_name},
        )

    def add(
        self,
        ids: list[str],
        embeddings: list[list[float]],
        texts: list[str],
        metadatas: list[dict[str, Any]],
    ) -> None:
        """Save chunks with their vectors, 256 at a time."""
        batch = 256
        for start in range(0, len(ids), batch):
            end = start + batch
            self.collection.add(
                ids=ids[start:end],
                embeddings=embeddings[start:end],
                documents=texts[start:end],
                metadatas=metadatas[start:end],
            )

    def query(self, embedding: list[float], k: int, document_ids: list[int] | None = None) -> list[Hit]:
        """The `k` chunks closest to the question vector, optionally only from some documents."""
        total = self.collection.count()
        if total == 0:
            return []
        where: dict[str, Any] | None = None
        if document_ids:
            ids = [int(i) for i in document_ids]
            where = {"document_id": ids[0]} if len(ids) == 1 else {"document_id": {"$in": ids}}
        try:
            result = self.collection.query(
                query_embeddings=[embedding],
                n_results=max(1, min(k, total)),
                where=where,
                include=["documents", "metadatas", "distances"],
            )
        except Exception as exc:
            raise DocumentError(f"Searching the documents failed: {exc}") from exc

        # Chroma returns one list per question; we asked one question, so take item [0].
        texts = (result.get("documents") or [[]])[0] or []
        metas = (result.get("metadatas") or [[]])[0] or []
        distances = (result.get("distances") or [[]])[0] or []
        hits: list[Hit] = []
        for text, meta, distance in zip(texts, metas, distances):
            meta = meta or {}
            hits.append(
                Hit(
                    text=text or "",
                    document_id=int(meta.get("document_id", 0)),
                    filename=str(meta.get("filename", "?")),
                    page=int(meta.get("page", 0)),
                    distance=float(distance),
                )
            )
        return hits

    def delete_document(self, document_id: int) -> None:
        """Remove every chunk of one document."""
        self.collection.delete(where={"document_id": int(document_id)})

    def count(self) -> int:
        """How many chunks are stored."""
        return self.collection.count()

    def reset(self) -> None:
        """Delete every vector in this collection."""
        self._client.delete_collection(self._name)
        self.collection = self._open()
