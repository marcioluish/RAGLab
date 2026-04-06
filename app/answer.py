from __future__ import annotations

from pathlib import Path
from typing import Any

from chromadb import PersistentClient
from litellm import completion
from pydantic import BaseModel, Field
from tenacity import retry, wait_exponential

from config import CHROMA_PATH, COLLECTION_NAME, RAGConfig
from embeddings import get_embedding
from pipeline_status import StatusCallback, report

wait = wait_exponential(multiplier=1, min=10, max=240)

SYSTEM_PROMPT = """\
You are a knowledgeable, friendly assistant answering questions based on the provided documents.
Your answer will be evaluated for accuracy, relevance and completeness, so make sure it only answers the question and fully answers it.
If you don't know the answer, say so.
For context, here are specific extracts from the knowledge base that might be directly relevant to the user's question:
{context}

With this context, please answer the user's question. Be accurate, relevant and complete."""


class Result(BaseModel):
    page_content: str
    metadata: dict[str, Any]


class RankOrder(BaseModel):
    order: list[int] = Field(
        description="The order of relevance of chunks, from most relevant to least relevant, by chunk id number"
    )


class QueryVariants(BaseModel):
    queries: list[str] = Field(
        description="A list of 3-4 reformulated search queries for the knowledge base"
    )


def _get_collection():
    chroma = PersistentClient(path=CHROMA_PATH)
    return chroma.get_or_create_collection(COLLECTION_NAME)


def _completion_kwargs(config: RAGConfig) -> dict:
    return {
        "temperature": config.temperature,
        "top_p": config.top_p,
        "max_tokens": config.max_tokens,
    }


# ---------------------------------------------------------------------------
# Core retrieval
# ---------------------------------------------------------------------------

def vector_search(
    question: str,
    config: RAGConfig,
    on_status: StatusCallback = None,
) -> list[Result]:
    collection = _get_collection()
    embedding = get_embedding(
        question,
        config.embedding_model,
        on_status=on_status,
    )
    results = collection.query(query_embeddings=[embedding], n_results=config.retrieval_k)
    return [
        Result(page_content=doc, metadata=meta)
        for doc, meta in zip(results["documents"][0], results["metadatas"][0])
    ]


def vector_search_with_distances(
    question: str,
    config: RAGConfig,
    on_status: StatusCallback = None,
) -> tuple[list[Result], list[float]]:
    """Vector search returning both results and their distance scores."""
    collection = _get_collection()
    embedding = get_embedding(question, config.embedding_model, on_status=on_status)
    results = collection.query(
        query_embeddings=[embedding], n_results=config.retrieval_k, include=["documents", "metadatas", "distances"]
    )
    chunks = [
        Result(page_content=doc, metadata=meta)
        for doc, meta in zip(results["documents"][0], results["metadatas"][0])
    ]
    distances = results["distances"][0]
    return chunks, distances


# ---------------------------------------------------------------------------
# Technique: BM25 / keyword hybrid search
# ---------------------------------------------------------------------------

def keyword_search(query: str, source_texts: list[Result] | None = None, max_results: int = 5) -> list[Result]:
    """Simple keyword search across the stored documents in ChromaDB."""
    collection = _get_collection()
    try:
        results = collection.query(
            query_texts=[query], n_results=max_results, include=["documents", "metadatas"]
        )
    except Exception:
        return []
    return [
        Result(page_content=doc, metadata=meta)
        for doc, meta in zip(results["documents"][0], results["metadatas"][0])
    ]


# ---------------------------------------------------------------------------
# Technique: HyDE (Hypothetical Document Embeddings)
# ---------------------------------------------------------------------------

@retry(wait=wait)
def generate_hypothetical_answer(question: str, config: RAGConfig) -> str:
    prompt = f"""\
Write a short, factual paragraph that would directly answer the following question.
This will be used to find relevant documents, so be specific and include likely keywords.

Question: {question}

Write ONLY the hypothetical answer paragraph, nothing else."""
    response = completion(
        model=config.answer_model,
        messages=[{"role": "user", "content": prompt}],
        **_completion_kwargs(config),
    )
    return response.choices[0].message.content


def hyde_search(
    question: str,
    config: RAGConfig,
    on_status: StatusCallback = None,
) -> list[Result]:
    hypothetical = generate_hypothetical_answer(question, config)
    return vector_search(hypothetical, config, on_status=on_status)


# ---------------------------------------------------------------------------
# Technique: Multi-query expansion
# ---------------------------------------------------------------------------

@retry(wait=wait)
def generate_query_variants(question: str, config: RAGConfig) -> list[str]:
    prompt = f"""\
You are a search query generator. Given a user question, generate 3-4 alternative search queries
that approach the question from different angles to improve retrieval coverage.

User question: {question}

Generate diverse queries that would surface different relevant documents."""
    response = completion(
        model=config.answer_model,
        messages=[{"role": "user", "content": prompt}],
        response_format=QueryVariants,
        **_completion_kwargs(config),
    )
    return QueryVariants.model_validate_json(response.choices[0].message.content).queries


def multi_query_search(
    question: str,
    config: RAGConfig,
    on_status: StatusCallback = None,
) -> list[Result]:
    variants = generate_query_variants(question, config)
    all_chunks: list[Result] = []
    seen: set[str] = set()
    for q in variants:
        for chunk in vector_search(q, config, on_status=on_status):
            if chunk.page_content not in seen:
                seen.add(chunk.page_content)
                all_chunks.append(chunk)
    return all_chunks


# ---------------------------------------------------------------------------
# Technique: Query rewriting
# ---------------------------------------------------------------------------

@retry(wait=wait)
def rewrite_query(question: str, history: list[dict] | None, config: RAGConfig) -> str:
    history = history or []
    formatted_history = "\n".join(
        f"{turn.get('role', 'user').title()}: {turn.get('content', '')}"
        for turn in history[-6:]
    ) if history else "None"
    prompt = f"""\
You are answering questions based on a set of uploaded documents.
You are about to look up information in a knowledge base to answer the user's question.

Conversation history:
{formatted_history}

Current question: {question}

Respond ONLY with a short, refined search query most likely to surface relevant content."""
    response = completion(
        model=config.answer_model,
        messages=[{"role": "system", "content": prompt}],
    )
    return response.choices[0].message.content


# ---------------------------------------------------------------------------
# Technique: Reranking
# ---------------------------------------------------------------------------

@retry(wait=wait)
def rerank(question: str, chunks: list[Result], config: RAGConfig) -> list[Result]:
    if not chunks:
        return []
    system_prompt = """\
You are a document re-ranker.
You are provided with a question and a list of relevant text chunks.
Rank the chunks by relevance to the question, most relevant first.
Reply only with the ranked chunk ids. Include all chunk ids."""
    user_prompt = f"Question:\n\n{question}\n\nChunks:\n\n"
    for i, chunk in enumerate(chunks):
        user_prompt += f"# CHUNK ID: {i + 1}:\n\n{chunk.page_content}\n\n"
    user_prompt += "Reply only with the list of ranked chunk ids."
    response = completion(
        model=config.rerank_model,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        response_format=RankOrder,
    )
    order = RankOrder.model_validate_json(response.choices[0].message.content).order
    valid = [i for i in order if 1 <= i <= len(chunks)]
    return [chunks[i - 1] for i in valid]


# ---------------------------------------------------------------------------
# Merge helper
# ---------------------------------------------------------------------------

def merge_chunks(*chunk_lists: list[Result]) -> list[Result]:
    merged: list[Result] = []
    seen: set[str] = set()
    for chunk_list in chunk_lists:
        for chunk in chunk_list:
            if chunk.page_content not in seen:
                seen.add(chunk.page_content)
                merged.append(chunk)
    return merged


# ---------------------------------------------------------------------------
# RAG message construction
# ---------------------------------------------------------------------------

def make_rag_messages(
    question: str, history: list[dict] | None, chunks: list[Result]
) -> list[dict]:
    context = "\n\n".join(
        f"Extract from {chunk.metadata.get('source', 'unknown')}:\n{chunk.page_content}"
        for chunk in chunks
    )
    system_prompt = SYSTEM_PROMPT.format(context=context)
    return (
        [{"role": "system", "content": system_prompt}]
        + (history or [])
        + [{"role": "user", "content": question}]
    )


# ---------------------------------------------------------------------------
# Main retrieval orchestrator
# ---------------------------------------------------------------------------

def fetch_context(
    question: str,
    history: list[dict] | None,
    config: RAGConfig,
    on_status: StatusCallback = None,
) -> list[Result]:
    """Retrieve context using the configured techniques (static pipeline, no strategy wrapper)."""
    chunk_sets: list[list[Result]] = []

    report(on_status, "Searching knowledge base...")
    chunks_original = vector_search(
        question, config, on_status=on_status,
    )
    chunk_sets.append(chunks_original)

    if config.query_rewriting:
        report(on_status, "Rewriting query...")
        rewritten = rewrite_query(question, history, config)
        chunks_rewritten = vector_search(
            rewritten, config, on_status=on_status,
        )
        chunk_sets.append(chunks_rewritten)

    if config.hyde:
        report(on_status, "Generating hypothetical answer (HyDE)...")
        chunks_hyde = hyde_search(question, config, on_status=on_status)
        chunk_sets.append(chunks_hyde)

    if config.multi_query:
        report(on_status, "Expanding query into variants...")
        chunks_multi = multi_query_search(
            question, config, on_status=on_status,
        )
        chunk_sets.append(chunks_multi)

    if config.hybrid_search:
        report(on_status, "Running keyword search...")
        chunks_keyword = keyword_search(question)
        chunk_sets.append(chunks_keyword)

    merged = merge_chunks(*chunk_sets)

    if config.reranking and merged:
        report(on_status, "Reranking results...")
        merged = rerank(question, merged, config)

    return merged[: config.final_k]


# ---------------------------------------------------------------------------
# Answer generation
# ---------------------------------------------------------------------------

@retry(wait=wait)
def generate_answer(
    question: str,
    history: list[dict] | None,
    chunks: list[Result],
    config: RAGConfig,
) -> str:
    messages = make_rag_messages(question, history, chunks)
    response = completion(model=config.answer_model, messages=messages, **_completion_kwargs(config))
    return response.choices[0].message.content


def answer_question(
    question: str,
    history: list[dict] | None = None,
    config: RAGConfig | None = None,
    on_status: StatusCallback = None,
) -> tuple[str, list[Result]]:
    """Static pipeline: retrieve context, generate answer."""
    config = config or RAGConfig()
    chunks = fetch_context(
        question, history, config, on_status=on_status,
    )
    report(on_status, "Generating answer...")
    answer = generate_answer(question, history, chunks, config)
    return answer, chunks
