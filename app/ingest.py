import tempfile
import zipfile
from pathlib import Path
from typing import Any

import pymupdf4llm
from chromadb import PersistentClient
from litellm import completion
from pydantic import BaseModel, Field
from tenacity import retry, wait_exponential

from config import CHROMA_PATH, COLLECTION_NAME, RAGConfig, SUPPORTED_FILE_TYPES
from embeddings import get_embeddings
from pipeline_status import StatusCallback, report

wait = wait_exponential(multiplier=1, min=10, max=240)


class Result(BaseModel):
    page_content: str
    metadata: dict[str, Any]


class Chunk(BaseModel):
    headline: str = Field(
        description="A brief heading for this chunk, typically a few words, that is most likely to be surfaced in a query",
    )
    summary: str = Field(
        description="A few sentences summarizing the content of this chunk to answer common questions",
    )
    original_text: str = Field(
        description="The original text of this chunk from the provided document, exactly as is, not changed in any way",
    )

    def as_result(self, source: str, doc_type: str) -> Result:
        return Result(
            page_content=f"{self.headline}\n\n{self.summary}\n\n{self.original_text}",
            metadata={"source": source, "type": doc_type},
        )


class Chunks(BaseModel):
    chunks: list[Chunk]


class FileValidationError(Exception):
    pass


def validate_file(file_path: str) -> None:
    path = Path(file_path)
    suffix = path.suffix.lower()
    if suffix not in SUPPORTED_FILE_TYPES:
        raise FileValidationError(
            f"Unsupported file format: '{suffix}'. Only .pdf, .md, and .zip files are accepted."
        )


def validate_zip_contents(zip_path: str) -> list[str]:
    """Validate that a ZIP file contains only .pdf and .md files. Returns the list of valid names."""
    valid_extensions = {".pdf", ".md"}
    with zipfile.ZipFile(zip_path, "r") as zf:
        names = [n for n in zf.namelist() if not n.endswith("/")]
        for name in names:
            ext = Path(name).suffix.lower()
            if ext not in valid_extensions:
                raise FileValidationError(
                    f"ZIP contains unsupported file: '{name}'. Only .pdf and .md files are allowed inside ZIP archives."
                )
    return names


def pdf_to_markdown(file_path: str) -> str:
    return pymupdf4llm.to_markdown(file_path)


def read_uploaded_files(file_paths: list[str]) -> list[dict]:
    """Process uploaded files into document dicts ready for chunking."""
    documents: list[dict] = []

    for file_path in file_paths:
        validate_file(file_path)
        path = Path(file_path)
        suffix = path.suffix.lower()

        if suffix == ".zip":
            valid_names = validate_zip_contents(file_path)
            with zipfile.ZipFile(file_path, "r") as zf:
                with tempfile.TemporaryDirectory() as tmpdir:
                    zf.extractall(tmpdir)
                    for name in valid_names:
                        extracted = Path(tmpdir) / name
                        ext = extracted.suffix.lower()
                        if ext == ".pdf":
                            text = pdf_to_markdown(str(extracted))
                        else:
                            text = extracted.read_text(encoding="utf-8")
                        documents.append({"type": ext.lstrip("."), "source": name, "text": text})

        elif suffix == ".pdf":
            text = pdf_to_markdown(file_path)
            documents.append({"type": "pdf", "source": path.name, "text": text})

        elif suffix == ".md":
            text = path.read_text(encoding="utf-8")
            documents.append({"type": "md", "source": path.name, "text": text})

    return documents


def make_chunking_prompt(document: dict, config: RAGConfig) -> str:
    estimated_chunks = max(1, len(document["text"]) // config.chunk_size + 1)
    overlap_words = max(10, config.chunk_overlap_pct)
    return f"""\
You take a document and split it into overlapping chunks for a knowledge base.

The document is of type: {document["type"]}
The document source is: {document["source"]}

A chatbot will use these chunks to answer questions about the document's content.
Divide the document so that the entire text is covered — don't leave anything out.
This document should be split into approximately {estimated_chunks} chunks, but adjust as appropriate so each chunk can answer specific questions.
Use about {overlap_words}% overlap between consecutive chunks for best retrieval results.

For each chunk, provide a headline, a summary, and the original text of the chunk.

Here is the document:

{document["text"]}

Respond with the chunks."""


@retry(wait=wait)
def chunk_document(document: dict, config: RAGConfig) -> list[Result]:
    messages = [{"role": "user", "content": make_chunking_prompt(document, config)}]
    response = completion(model=config.chunking_model, messages=messages, response_format=Chunks)
    reply = response.choices[0].message.content
    parsed = Chunks.model_validate_json(reply).chunks
    return [chunk.as_result(document["source"], document["type"]) for chunk in parsed]


def create_chunks(
    documents: list[dict],
    config: RAGConfig,
    on_status: StatusCallback = None,
) -> list[Result]:
    chunks: list[Result] = []
    total = len(documents)
    for i, doc in enumerate(documents):
        report(on_status, f"Chunking document {i + 1}/{total}: {doc['source']}...")
        chunks.extend(chunk_document(doc, config))
    return chunks


def embed_and_store(
    chunks: list[Result],
    config: RAGConfig,
    on_status: StatusCallback = None,
) -> int:
    """Embed chunks and store in ChromaDB. Returns the number of stored documents."""
    chroma = PersistentClient(path=CHROMA_PATH)
    if COLLECTION_NAME in [c.name for c in chroma.list_collections()]:
        chroma.delete_collection(COLLECTION_NAME)

    report(on_status, f"Embedding {len(chunks)} chunks...")
    texts = [chunk.page_content for chunk in chunks]
    all_vectors = get_embeddings(
        texts, config.embedding_model, on_status=on_status,
    )

    report(on_status, "Storing embeddings in ChromaDB...")
    collection = chroma.get_or_create_collection(COLLECTION_NAME)
    ids = [str(i) for i in range(len(chunks))]
    metas = [chunk.metadata for chunk in chunks]
    collection.add(ids=ids, embeddings=all_vectors, documents=texts, metadatas=metas)
    return collection.count()


def ingest_files(
    file_paths: list[str],
    config: RAGConfig,
    on_status: StatusCallback = None,
) -> tuple[int, int]:
    """Full ingestion pipeline. Returns (num_documents, num_chunks)."""
    report(on_status, "Validating and reading files...")
    documents = read_uploaded_files(file_paths)
    if not documents:
        raise FileValidationError("No valid documents found in uploaded files.")
    chunks = create_chunks(documents, config, on_status)
    num_stored = embed_and_store(chunks, config, on_status)
    return len(documents), num_stored
