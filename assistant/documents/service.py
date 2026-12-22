"""Document service: upload, search, ask, summarize, key points, delete.

This is plain Python with no knowledge of the chat agent. The agent's tools
and the Documents page both call it.

How a question is answered (RAG = Retrieval-Augmented Generation):
  1. Turn the question into a vector.
  2. Find the closest chunks in Chroma (retrieval).
  3. Give only those chunks to the model and ask it to answer with [n] citations.
"""

import difflib
import hashlib
import logging
import re
from collections.abc import Callable
from datetime import datetime
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy import select

from assistant import prompts
from assistant.config import Settings, get_settings
from assistant.db import now as db_now
from assistant.db import session_scope
from assistant.documents.chunker import Chunk, chunk_pages, group_into_sections
from assistant.documents.pdf_reader import check_has_text, read_pdf
from assistant.errors import DocumentError
from assistant.models import Document

log = logging.getLogger(__name__)

# progress(done, total, message): lets the UI show a progress bar.
ProgressFn = Callable[[int, int, str], None]

_SAFE_NAME = re.compile(r"[^A-Za-z0-9._ -]+")
_CITATION = re.compile(r"\[(\d+)\]")


class DocumentInfo(BaseModel):
    """A document as the rest of the app sees it (a plain copy of the database row)."""

    model_config = ConfigDict(from_attributes=True)

    id: int
    filename: str
    page_count: int
    chunk_count: int
    uploaded_at: datetime
    summary: str | None = None
    key_points: list[str] | None = None


class IngestResult(BaseModel):
    """The result of an upload. `already_existed` is True for a file uploaded before."""

    document: DocumentInfo
    already_existed: bool = False


class Source(BaseModel):
    """One excerpt given to the model, shown under the answer as a reference."""

    number: int  # the [n] used in the answer
    document_id: int
    filename: str
    page: int
    excerpt: str


class Answer(BaseModel):
    """An answer to a question, with the sources it cited."""

    answer: str
    sources: list[Source] = Field(default_factory=list)


class KeyPoints(BaseModel):
    """The shape the model must fill when it lists key points (structured output)."""

    points: list[str] = Field(description="5 to 10 key points, each one short sentence")


def format_answer(answer: Answer) -> str:
    """Answer text plus a list of the sources it used (Markdown)."""
    if not answer.sources:
        return answer.answer
    lines = [answer.answer, "", "**Sources**"]
    lines += [f"- [{s.number}] {s.filename}, page {s.page}" for s in answer.sources]
    return "\n".join(lines)


def _report(progress: ProgressFn | None, done: int, total: int, message: str) -> None:
    """Tell the progress bar how far we are (if there is one)."""
    if progress is None:
        return
    try:
        progress(done, max(total, 1), message)
    except Exception:  # a broken progress bar must never break the work
        log.debug("Progress callback failed", exc_info=True)


def _normalize_name(text: str) -> str:
    """A file name for comparing: lower case, no ".pdf", and _ - . turned into spaces."""
    text = re.sub(r"\.pdf$", "", text.strip(), flags=re.IGNORECASE)
    return re.sub(r"[\s_\-.]+", " ", text.lower()).strip()


def _group_strings(items: list[str], limit: int) -> list[str]:
    """Pack strings into groups of at most `limit` characters."""
    groups: list[str] = []
    current: list[str] = []
    size = 0
    for item in items:
        item = item[:limit]
        if current and size + len(item) + 1 > limit:
            groups.append("\n".join(current))
            current, size = [], 0
        current.append(item)
        size += len(item) + 1
    if current:
        groups.append("\n".join(current))
    return groups


class DocumentService:
    """Everything the app can do with PDF documents."""

    def __init__(
        self,
        llm: Any = None,
        settings: Settings | None = None,
        embedder: Any = None,
        store: Any = None,
    ) -> None:
        """Keep the parts it needs. Missing parts are created later, when first used."""
        self.settings = settings or get_settings()
        self._llm = llm
        self._embedder = embedder
        self._store = store

    # Heavy parts are created the first time they are needed, so opening the
    # app is fast and tests can pass in fakes.
    @property
    def llm(self) -> Any:
        """The language model (Ollama)."""
        if self._llm is None:
            from assistant.llm import get_llm

            self._llm = get_llm()
        return self._llm

    @property
    def embedder(self) -> Any:
        """The embedding model."""
        if self._embedder is None:
            from assistant.documents.embeddings import get_embedder

            self._embedder = get_embedder()
        return self._embedder

    @property
    def store(self) -> Any:
        """The vector database (Chroma)."""
        if self._store is None:
            from assistant.documents.vector_store import VectorStore

            self._store = VectorStore(self.settings.chroma_dir, self.embedder.name)
        return self._store

    # ------------------------------------------------------------------ upload

    def ingest_bytes(self, data: bytes, filename: str, progress: ProgressFn | None = None) -> IngestResult:
        """Save a PDF, read it, chunk it, embed the chunks and store them."""
        name = Path(filename).name or "document.pdf"
        if not name.lower().endswith(".pdf"):
            raise DocumentError(f"'{name}' is not a PDF file.")
        size_mb = len(data) / (1024 * 1024)
        if size_mb > self.settings.max_upload_mb:
            raise DocumentError(
                f"'{name}' is {size_mb:.1f} MB; the limit is {self.settings.max_upload_mb} MB "
                "(change ASSISTANT_MAX_UPLOAD_MB in .env)."
            )
        if b"%PDF" not in data[:1024]:
            raise DocumentError(f"'{name}' does not look like a real PDF file.")

        # The SHA-256 fingerprint is the same for identical files, whatever their name.
        digest = hashlib.sha256(data).hexdigest()
        with session_scope() as session:
            existing = session.scalar(select(Document).where(Document.sha256 == digest))
            if existing is not None:
                return IngestResult(document=DocumentInfo.model_validate(existing), already_existed=True)

        self.settings.uploads_dir.mkdir(parents=True, exist_ok=True)
        safe_name = _SAFE_NAME.sub("_", name)[:150] or "document.pdf"
        stored = self.settings.uploads_dir / f"{digest[:12]}_{safe_name}"
        stored.write_bytes(data)
        try:
            info = self._index_file(stored, name, digest, progress)
        except Exception:
            stored.unlink(missing_ok=True)  # a failed upload leaves nothing behind
            raise
        return IngestResult(document=info)

    def ingest_path(self, path: str | Path, progress: ProgressFn | None = None) -> IngestResult:
        """Upload a PDF that is already on disk (used by scripts/ingest_folder.py)."""
        file_path = Path(path)
        if not file_path.is_file():
            raise DocumentError(f"File not found: {file_path}")
        return self.ingest_bytes(file_path.read_bytes(), file_path.name, progress)

    def _embed(self, chunks: list[Chunk], progress: ProgressFn | None) -> list[list[float]]:
        """Vectors for all chunks, made 64 at a time so the progress bar can move."""
        vectors: list[list[float]] = []
        batch = 64
        total_batches = max(1, (len(chunks) + batch - 1) // batch)
        for number, start in enumerate(range(0, len(chunks), batch), start=1):
            texts = [c.text for c in chunks[start : start + batch]]
            vectors.extend(self.embedder.embed_documents(texts))
            _report(progress, number, total_batches + 1, f"Creating embeddings ({number}/{total_batches})")
        if len(vectors) != len(chunks):
            raise DocumentError("Creating embeddings failed: the number of vectors does not match.")
        return vectors

    def _add_vectors(self, document_id: int, filename: str, chunks: list[Chunk], vectors: list[list[float]]) -> None:
        """Save the chunks of one document in the vector store, with their page numbers."""
        ids = [f"doc{document_id}-chunk{c.index}" for c in chunks]
        metadatas = [
            {"document_id": document_id, "filename": filename, "page": c.page_number, "chunk": c.index}
            for c in chunks
        ]
        self.store.add(ids, vectors, [c.text for c in chunks], metadatas)

    def _index_file(self, stored: Path, filename: str, digest: str, progress: ProgressFn | None) -> DocumentInfo:
        """Read, chunk and embed a saved PDF, then save its row and its vectors."""
        _report(progress, 0, 1, "Reading the PDF text")
        pages = read_pdf(stored)
        char_count = check_has_text(pages, filename)
        chunks = chunk_pages(pages, self.settings.chunk_size, self.settings.chunk_overlap)
        if not chunks:
            raise DocumentError(f"Could not find any text to index in '{filename}'.")

        vectors = self._embed(chunks, progress)

        with session_scope() as session:
            document = Document(
                filename=filename,
                stored_path=str(stored),
                sha256=digest,
                page_count=len(pages),
                chunk_count=len(chunks),
                char_count=char_count,
                uploaded_at=db_now(),
            )
            session.add(document)
            session.flush()  # gives the new row its id
            try:
                self._add_vectors(document.id, filename, chunks, vectors)
            except Exception as exc:
                self._safe_delete_vectors(document.id)
                raise DocumentError(f"Could not save '{filename}' to the vector database: {exc}") from exc
            info = DocumentInfo.model_validate(document)

        _report(progress, 1, 1, "Done")
        log.info("Indexed %s: %d pages, %d chunks", filename, len(pages), len(chunks))
        return info

    def reindex_all(self, progress: ProgressFn | None = None) -> int:
        """Rebuild every document's vectors (needed after changing the embedding model)."""
        documents = self.list_documents()
        done = 0
        for number, info in enumerate(documents, start=1):
            _report(progress, number - 1, len(documents), f"Re-indexing {info.filename}")
            with session_scope() as session:
                row = session.get(Document, info.id)
                path = Path(row.stored_path) if row else None
            if path is None or not path.exists():
                log.warning("Skipping %s: stored file is missing", info.filename)
                continue
            pages = read_pdf(path)
            chunks = chunk_pages(pages, self.settings.chunk_size, self.settings.chunk_overlap)
            vectors = self._embed(chunks, None)
            self._safe_delete_vectors(info.id)
            self._add_vectors(info.id, info.filename, chunks, vectors)
            with session_scope() as session:
                row = session.get(Document, info.id)
                if row is not None:
                    row.chunk_count = len(chunks)
            done += 1
        _report(progress, len(documents), len(documents), "Done")
        return done

    # ------------------------------------------------------------------ listing

    def list_documents(self) -> list[DocumentInfo]:
        """All documents, newest first."""
        with session_scope() as session:
            rows = session.scalars(select(Document).order_by(Document.uploaded_at.desc(), Document.id.desc()))
            return [DocumentInfo.model_validate(row) for row in rows]

    def get(self, document_id: int) -> DocumentInfo:
        """One document by its number, or a clear error if it does not exist."""
        with session_scope() as session:
            row = session.get(Document, int(document_id))
            if row is None:
                raise DocumentError(f"There is no document #{document_id}.")
            return DocumentInfo.model_validate(row)

    def resolve(self, ref: str | int | None, fallback_id: int | None = None) -> DocumentInfo:
        """Find a document from what the user called it: a number, a file name or part of one.

        Order: number ("#2") -> exact name -> part of a name -> a similar name.
        With no name given: the last document used, or the only one there is.
        """
        documents = self.list_documents()
        if not documents:
            raise DocumentError("No documents uploaded yet. Upload a PDF first (chat sidebar or Documents page).")
        listing = ", ".join(f"#{d.id} {d.filename}" for d in documents[:8])

        if ref is None or str(ref).strip() == "":
            for doc in documents:
                if doc.id == fallback_id:
                    return doc
            if len(documents) == 1:
                return documents[0]
            raise DocumentError(f"Which document do you mean? You have: {listing}.")

        text = str(ref).strip()
        number = re.fullmatch(r"(?:doc(?:ument)?\s*)?#?\s*(\d+)", text, flags=re.IGNORECASE)
        if number:
            return self.get(int(number.group(1)))

        wanted = _normalize_name(text)
        names = [(_normalize_name(d.filename), d) for d in documents]

        exact = [d for name, d in names if name == wanted]
        if len(exact) == 1:
            return exact[0]
        partial = [d for name, d in names if wanted and wanted in name]
        if len(partial) == 1:
            return partial[0]
        if not partial:
            close = difflib.get_close_matches(wanted, [name for name, _ in names], n=1, cutoff=0.45)
            if close:
                return next(d for name, d in names if name == close[0])
        candidates = exact or partial
        if candidates:
            options = ", ".join(f"#{d.id} {d.filename}" for d in candidates[:5])
            raise DocumentError(f"Several documents match '{text}': {options}. Which one?")
        raise DocumentError(f"I couldn't find a document called '{text}'. You have: {listing}.")

    def delete(self, document_id: int) -> DocumentInfo:
        """Remove a document: its row, its vectors and its stored file."""
        with session_scope() as session:
            row = session.get(Document, int(document_id))
            if row is None:
                raise DocumentError(f"There is no document #{document_id}.")
            info = DocumentInfo.model_validate(row)
            path = Path(row.stored_path)
            session.delete(row)
        self._safe_delete_vectors(info.id)
        path.unlink(missing_ok=True)
        log.info("Deleted document %s", info.filename)
        return info

    def _safe_delete_vectors(self, document_id: int) -> None:
        """Delete a document's vectors; a failure is logged instead of stopping the app."""
        try:
            self.store.delete_document(document_id)
        except Exception:
            log.exception("Could not delete vectors of document %s", document_id)

    # ------------------------------------------------------------------ questions

    def search(self, question: str, document_ids: list[int] | None = None, k: int | None = None) -> list[Any]:
        """The chunks closest in meaning to the question (retrieval only, no model)."""
        if not question or not question.strip():
            raise DocumentError("Please type a question.")
        vector = self.embedder.embed_query(question.strip())
        return self.store.query(vector, k or self.settings.top_k, document_ids)

    def ask(self, question: str, document_ids: list[int] | None = None) -> Answer:
        """Answer a question from the documents, with numbered sources."""
        if not self.list_documents():
            return Answer(answer="You haven't uploaded any documents yet. Upload a PDF first, then ask me about it.")
        hits = self.search(question, document_ids)
        if not hits:
            return Answer(answer="I couldn't find anything related to that in your documents.")

        sources = [
            Source(number=i, document_id=h.document_id, filename=h.filename, page=h.page, excerpt=h.text)
            for i, h in enumerate(hits, start=1)
        ]
        context = "\n\n".join(f"[{s.number}] {s.filename}, page {s.page}:\n{s.excerpt}" for s in sources)
        messages = [
            {"role": "system", "content": prompts.DOC_QA_SYSTEM},
            {"role": "user", "content": prompts.DOC_QA_USER.format(context=context, question=question.strip())},
        ]
        reply = self.llm.chat(messages, temperature=0.1)
        text = reply.content.strip() or "I couldn't produce an answer. Please rephrase the question."

        # Keep only the sources the answer actually cites.
        cited = {int(n) for n in _CITATION.findall(text)}
        if cited:
            sources = [s for s in sources if s.number in cited]
        elif "couldn't find" in text.lower():
            sources = []
        return Answer(answer=text, sources=sources)

    # ------------------------------------------------------------------ summaries

    def _section_notes(self, document_id: int, force: bool, progress: ProgressFn | None) -> tuple[str, list[str]]:
        """Notes for each section of the document (the "map" step; made once, then reused)."""
        with session_scope() as session:
            row = session.get(Document, int(document_id))
            if row is None:
                raise DocumentError(f"There is no document #{document_id}.")
            filename = row.filename
            path = Path(row.stored_path)
            if row.section_notes and not force:
                return filename, list(row.section_notes)

        if not path.exists():
            raise DocumentError("The stored PDF file is missing. Delete the document and upload it again.")
        sections = group_into_sections(read_pdf(path), self.settings.summary_section_chars)
        notes: list[str] = []
        total = len(sections) + 1
        for number, section in enumerate(sections, start=1):
            _report(progress, number - 1, total,
                    f"Reading section {number} of {len(sections)} (pages {section.first_page}-{section.last_page})")
            messages = [
                {"role": "system", "content": prompts.SECTION_NOTES_SYSTEM},
                {"role": "user", "content": prompts.SECTION_NOTES_USER.format(
                    filename=filename, first=section.first_page, last=section.last_page, text=section.text)},
            ]
            note = self.llm.chat(messages, temperature=0.1).content.strip()
            if note:
                notes.append(f"(pages {section.first_page}-{section.last_page})\n{note}")
        if not notes:
            raise DocumentError("Could not read any text to summarize.")

        with session_scope() as session:
            row = session.get(Document, int(document_id))
            if row is not None:
                row.section_notes = list(notes)
        return filename, notes

    def _condense(self, notes: list[str], limit: int) -> str:
        """If the notes are too long for the model, shorten them in rounds (the "reduce" step)."""
        text = "\n\n".join(notes)
        rounds = 0
        while len(text) > limit and rounds < 4:
            shorter: list[str] = []
            for group in _group_strings(notes, limit):
                messages = [
                    {"role": "system", "content": prompts.CONDENSE_SYSTEM},
                    {"role": "user", "content": group},
                ]
                shorter.append(self.llm.chat(messages, temperature=0.1).content.strip())
            notes = [n for n in shorter if n]
            text = "\n\n".join(notes)
            rounds += 1
        return text[:limit]

    def summarize(self, document_id: int, force: bool = False, progress: ProgressFn | None = None) -> str:
        """A short overview plus bullet points. Saved, so the second time is instant."""
        with session_scope() as session:
            row = session.get(Document, int(document_id))
            if row is None:
                raise DocumentError(f"There is no document #{document_id}.")
            if row.summary and not force:
                return row.summary

        filename, notes = self._section_notes(document_id, force, progress)
        notes_text = self._condense(notes, self.settings.summary_section_chars)
        _report(progress, 9, 10, "Writing the summary")
        messages = [
            {"role": "system", "content": prompts.SUMMARY_SYSTEM},
            {"role": "user", "content": prompts.SUMMARY_USER.format(filename=filename, notes=notes_text)},
        ]
        summary = self.llm.chat(messages, temperature=0.2).content.strip()
        if not summary:
            raise DocumentError("The model returned an empty summary. Please try again.")

        with session_scope() as session:
            row = session.get(Document, int(document_id))
            if row is not None:
                row.summary = summary
        _report(progress, 10, 10, "Done")
        return summary

    def key_points(self, document_id: int, force: bool = False, progress: ProgressFn | None = None) -> list[str]:
        """The 5-10 most important points. Saved, so the second time is instant."""
        with session_scope() as session:
            row = session.get(Document, int(document_id))
            if row is None:
                raise DocumentError(f"There is no document #{document_id}.")
            if row.key_points and not force:
                return list(row.key_points)

        filename, notes = self._section_notes(document_id, force, progress)
        notes_text = self._condense(notes, self.settings.summary_section_chars)
        _report(progress, 9, 10, "Picking the key points")
        messages = [
            {"role": "system", "content": prompts.KEY_POINTS_SYSTEM},
            {"role": "user", "content": prompts.KEY_POINTS_USER.format(filename=filename, notes=notes_text)},
        ]
        result = self.llm.structured(messages, KeyPoints)
        points = [p.strip() for p in result.points if p and p.strip()][:12]
        if not points:
            raise DocumentError("The model returned no key points. Please try again.")

        with session_scope() as session:
            row = session.get(Document, int(document_id))
            if row is not None:
                row.key_points = list(points)
        _report(progress, 10, 10, "Done")
        return points
