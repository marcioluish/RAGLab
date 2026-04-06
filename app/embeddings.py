"""Unified embedding interface routing to OpenAI API or local sentence-transformers."""

from __future__ import annotations

from openai import OpenAI

from config import LOCAL_EMBEDDING_PREFIX
from pipeline_status import StatusCallback, report

_openai_client = None
_st_models: dict = {}


def _get_openai() -> OpenAI:
    global _openai_client
    if _openai_client is None:
        _openai_client = OpenAI()
    return _openai_client


def _is_local(model_name: str) -> bool:
    return model_name.startswith(LOCAL_EMBEDDING_PREFIX)


def _get_st_model(model_name: str, on_status: StatusCallback = None):
    """Lazy-load a sentence-transformers model."""
    real_name = model_name[len(LOCAL_EMBEDDING_PREFIX):]
    if real_name not in _st_models:
        report(on_status, f"Loading local embedding model: {real_name}...")
        from sentence_transformers import SentenceTransformer
        _st_models[real_name] = SentenceTransformer(real_name)
    return _st_models[real_name]


def get_embedding(text: str, model_name: str, on_status: StatusCallback = None) -> list[float]:
    """Embed a single text string."""
    if _is_local(model_name):
        st_model = _get_st_model(model_name, on_status)
        return st_model.encode(text, normalize_embeddings=True).tolist()
    return _get_openai().embeddings.create(model=model_name, input=[text]).data[0].embedding


def get_embeddings(texts: list[str], model_name: str, batch_size: int = 128, on_status: StatusCallback = None) -> list[list[float]]:
    """Embed a list of texts, batching for efficiency."""
    if _is_local(model_name):
        st_model = _get_st_model(model_name, on_status)
        return st_model.encode(texts, normalize_embeddings=True, batch_size=batch_size).tolist()

    all_vectors: list[list[float]] = []
    for i in range(0, len(texts), batch_size):
        batch = texts[i : i + batch_size]
        emb = _get_openai().embeddings.create(model=model_name, input=batch).data
        all_vectors.extend([e.embedding for e in emb])
    return all_vectors
