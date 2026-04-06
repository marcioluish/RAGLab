from pydantic import BaseModel, field_validator

LOCAL_EMBEDDING_PREFIX = "local/"

EMBEDDING_MODELS = [
    "text-embedding-3-small",
    "text-embedding-3-large",
    "local/all-MiniLM-L6-v2",
    "local/all-MiniLM-L12-v2",
    "local/all-mpnet-base-v2",
    "local/BAAI/bge-small-en-v1.5",
    "local/BAAI/bge-base-en-v1.5",
]

LLM_MODELS = [
    "openai/gpt-4.1-nano",
    "openai/gpt-4.1-mini",
    "openai/gpt-4.1",
    "groq/llama-3.3-70b-versatile",
    "groq/llama-3.1-8b-instant",
]

STRATEGIES = [
    "Static Pipeline",
    "Corrective RAG",
    "Confidence-Gated",
    "Structured Decisions",
    "Budget-Capped Agent",
]

CHROMA_PATH = "/app/data/chroma"
UPLOADS_PATH = "/app/data/uploads"
COLLECTION_NAME = "docs"

SUPPORTED_FILE_TYPES = [".pdf", ".md", ".zip"]


class RAGConfig(BaseModel):
    embedding_model: str = "text-embedding-3-large"
    answer_model: str = "openai/gpt-4.1-mini"
    rerank_model: str = "openai/gpt-4.1-nano"
    chunking_model: str = "openai/gpt-4.1-nano"

    temperature: float = 0.7 # moderate balance between creativity and accuracy
    top_p: float = 1.0 # set of tokens whose cumulative probability exceeds p
    max_tokens: int = 1024

    retrieval_k: int = 20 # number of chunks to retrieve
    final_k: int = 10 # number of chunks to return to the answer model

    query_rewriting: bool = True
    reranking: bool = True
    hybrid_search: bool = False
    hyde: bool = False
    multi_query: bool = False

    chunk_size: int = 100
    chunk_overlap_pct: int = 25

    strategy: str = "Static Pipeline"

    @field_validator("final_k")
    @classmethod
    def final_k_lte_retrieval_k(cls, v, info):
        retrieval_k = info.data.get("retrieval_k", 20)
        if v > retrieval_k:
            return retrieval_k
        return v
