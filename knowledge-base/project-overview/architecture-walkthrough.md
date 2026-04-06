# RAGLab — Architecture Walkthrough

A comprehensive technical walkthrough of the RAGLab project for software engineers and architects.

---

## Table of Contents

1. [Project Overview](#1-project-overview)
2. [Repository Structure](#2-repository-structure)
3. [Infrastructure & Deployment](#3-infrastructure--deployment)
4. [Configuration System](#4-configuration-system)
5. [Embedding Layer](#5-embedding-layer)
6. [Ingestion Pipeline](#6-ingestion-pipeline)
7. [Retrieval & Answer Pipeline](#7-retrieval--answer-pipeline)
8. [Agentic Strategies](#8-agentic-strategies)
9. [Evaluation Framework](#9-evaluation-framework)
10. [Frontend / Gradio UI](#10-frontend--gradio-ui)
11. [End-to-End Data Flow](#11-end-to-end-data-flow)
12. [LLM Usage Map](#12-llm-usage-map)
13. [Key Design Decisions](#13-key-design-decisions)

---

## 1. Project Overview

RAGLab is a configurable Retrieval-Augmented Generation workbench. It allows a user to:

- Upload documents (PDF, Markdown, ZIP archives)
- Configure every aspect of the RAG pipeline from the UI: embedding model, chunking parameters, retrieval techniques, answer generation model, and retrieval strategy
- Chat with the ingested documents using one of five retrieval strategies (from static to agentic)
- Evaluate RAG quality using a structured test suite with retrieval metrics and LLM-as-a-judge scoring

The system is containerised with Docker and served via a Gradio web interface on port 7860.

### Core frameworks

| Concern | Framework |
|---|---|
| Web UI | [Gradio](https://gradio.app) |
| LLM calls (generation) | [litellm](https://docs.litellm.ai) — unified API supporting OpenAI, Groq, Ollama, etc. |
| Embeddings (API) | [OpenAI Python SDK](https://github.com/openai/openai-python) |
| Embeddings (local) | [sentence-transformers](https://sbert.net) |
| Vector database | [ChromaDB](https://docs.trychroma.com) (persistent, file-backed) |
| Data validation | [Pydantic v2](https://docs.pydantic.dev) |
| Retry logic | [tenacity](https://tenacity.readthedocs.io) |
| PDF conversion | [pymupdf4llm](https://pymupdf.readthedocs.io/en/latest/pymupdf4llm/) |

---

## 2. Repository Structure

```
RAGLab/
├── .env.example                      # API key template
├── .env                              # Actual API keys (git-ignored)
├── .gitignore
├── docker-compose.yml                # Service orchestration
│
├── knowledge-base/
│   ├── agentic-implementations.md    # Documentation of agentic patterns
│   └── architecture-walkthrough.md   # This file
│
└── app/                              # Application code (Docker build context)
    ├── Dockerfile
    ├── requirements.txt
    ├── app.py                        # Gradio UI — main entry point
    ├── config.py                     # Centralised configuration & RAGConfig model
    ├── embeddings.py                 # Unified embedding interface (OpenAI / local)
    ├── ingest.py                     # File upload, chunking, embedding, storage
    ├── answer.py                     # Retrieval techniques & answer generation
    ├── strategies.py                 # Agentic retrieval strategies
    └── evaluation/
        ├── __init__.py
        ├── test.py                   # TestQuestion model & JSONL loader
        ├── utils.py                  # Retrieval metrics & LLM-as-judge scoring
        └── eval.py                   # Evaluation orchestration
```

---

## 3. Infrastructure & Deployment

### Docker Compose — [`docker-compose.yml`](../docker-compose.yml)

Defines a single `app` service:

```
services:
  app:
    build: ./app          ← build context is the app/ directory
    ports: "7860:7860"    ← Gradio default port
    env_file: .env        ← injects API keys into the container
    volumes:
      - chroma_data:/app/data/chroma   ← persistent vector DB
      - uploads:/app/data/uploads      ← persistent uploaded files
```

Named volumes (`chroma_data`, `uploads`) survive container restarts. The network is a simple bridge (`raglab-network`).

### Dockerfile — [`app/Dockerfile`](../app/Dockerfile)

```
python:3.11-slim
  → pip install requirements.txt
  → COPY application code
  → mkdir /app/data/chroma /app/data/uploads
  → EXPOSE 7860
  → CMD python app.py
```

### Environment — [`.env.example`](../.env.example)

Two API keys:

| Variable | Required when |
|---|---|
| `OPENAI_API_KEY` | Using any OpenAI embedding model or `openai/*` LLM |
| `GROQ_API_KEY` | Using any `groq/*` LLM |

Neither is required if using only local embedding models and a self-hosted LLM via Ollama/litellm.

---

## 4. Configuration System

**File:** [`app/config.py`](../app/config.py)

This is the single source of truth for all tunable parameters. Every UI control maps to a field in `RAGConfig`, and every pipeline function accepts a `RAGConfig` instance.

### Constants

| Constant | Purpose |
|---|---|
| `LOCAL_EMBEDDING_PREFIX` | String prefix (`"local/"`) that routes to sentence-transformers instead of OpenAI |
| `EMBEDDING_MODELS` | Curated list of 7 embedding models (2 OpenAI API + 5 local) |
| `LLM_MODELS` | Curated list of 5 generation models (3 OpenAI + 2 Groq) |
| `STRATEGIES` | The 5 retrieval strategy names |
| `CHROMA_PATH` | Container path for ChromaDB persistence |
| `UPLOADS_PATH` | Container path for uploaded files |
| `COLLECTION_NAME` | ChromaDB collection name (`"docs"`) |
| `SUPPORTED_FILE_TYPES` | Allowed upload extensions: `.pdf`, `.md`, `.zip` |

### `RAGConfig` (Pydantic model)

Every user-facing knob is a field with a sensible default:

| Field group | Fields | Defaults |
|---|---|---|
| **LLM selection** | `embedding_model`, `answer_model`, `rerank_model`, `chunking_model` | `text-embedding-3-large`, `gpt-4.1-mini`, `gpt-4.1-nano`, `gpt-4.1-nano` |
| **Generation params** | `temperature`, `top_p`, `max_tokens` | `0.7`, `1.0`, `1024` |
| **Retrieval params** | `retrieval_k`, `final_k` | `20`, `10` |
| **Technique toggles** | `query_rewriting`, `reranking`, `hybrid_search`, `hyde`, `multi_query` | `True`, `True`, `False`, `False`, `False` |
| **Chunking** | `chunk_size`, `chunk_overlap_pct` | `100`, `25` |
| **Strategy** | `strategy` | `"Static Pipeline"` |

A Pydantic `field_validator` on `final_k` ensures it never exceeds `retrieval_k`.

### How the UI maps to `RAGConfig`

In [`app/app.py`](../app/app.py), the function `_build_config(*setup_values)` (line 69) takes the 13 UI component values in a fixed order and constructs a `RAGConfig`. Every handler (chat, file upload, evaluation) calls `_build_config` to get the current configuration snapshot.

---

## 5. Embedding Layer

**File:** [`app/embeddings.py`](../app/embeddings.py)

A thin routing layer that provides two functions:

| Function | Signature | Purpose |
|---|---|---|
| `get_embedding` | `(text: str, model_name: str) → list[float]` | Embed a single text |
| `get_embeddings` | `(texts: list[str], model_name: str, batch_size=128) → list[list[float]]` | Embed a batch |

### Routing logic

```
model_name starts with "local/" ?
  ├── YES → sentence-transformers (local, free, no API key)
  │         Model loaded lazily, cached in _st_models dict.
  │         Normalised embeddings (unit vectors).
  │
  └── NO  → OpenAI Embeddings API (paid, requires OPENAI_API_KEY)
             Client created lazily, cached in _openai_client.
             Batched in groups of 128 texts.
```

### Available models

| Model | Dimensions | Backend | Cost |
|---|---|---|---|
| `text-embedding-3-small` | 1536 | OpenAI API | Paid |
| `text-embedding-3-large` | 3072 | OpenAI API | Paid |
| `local/all-MiniLM-L6-v2` | 384 | sentence-transformers | Free |
| `local/all-MiniLM-L12-v2` | 384 | sentence-transformers | Free |
| `local/all-mpnet-base-v2` | 768 | sentence-transformers | Free |
| `local/BAAI/bge-small-en-v1.5` | 384 | sentence-transformers | Free |
| `local/BAAI/bge-base-en-v1.5` | 768 | sentence-transformers | Free |

**Important:** The embedding model used during ingestion must match the one used during retrieval. Changing the embedding model after ingestion requires re-ingesting all documents.

### Consumers

- [`ingest.py`](../app/ingest.py) calls `get_embeddings()` to embed all chunks during ingestion.
- [`answer.py`](../app/answer.py) calls `get_embedding()` to embed queries during retrieval.

---

## 6. Ingestion Pipeline

**File:** [`app/ingest.py`](../app/ingest.py)

The ingestion pipeline transforms uploaded files into embedded chunks stored in ChromaDB. It runs when the user clicks "Process & Ingest" in the UI.

### Pipeline stages

```
User uploads files
       │
       ▼
┌──────────────────┐
│  validate_file() │  Reject unsupported extensions (.pdf, .md, .zip only)
└────────┬─────────┘
         │
         ▼
┌────────────────────────┐
│  read_uploaded_files() │  Route by file type:
│                        │    .md  → read as UTF-8 text
│                        │    .pdf → pymupdf4llm.to_markdown()
│                        │    .zip → extract, validate contents, process each
└────────┬───────────────┘
         │
         ▼  list of {type, source, text} dicts
┌──────────────────┐
│  create_chunks() │  For each document → LLM-based chunking
└────────┬─────────┘
         │
         ▼  list of Result objects (page_content + metadata)
┌────────────────────┐
│  embed_and_store() │  Embed all chunks → store in ChromaDB
└────────────────────┘
```

### File validation

| Scenario | Behaviour |
|---|---|
| Unsupported extension | `FileValidationError` raised, shown in UI |
| ZIP with non-PDF/MD files | `FileValidationError` raised, names the offending file |
| ZIP with valid files | Extract to temp dir, process each individually |

### LLM-based chunking (lines 110-139)

Unlike simple fixed-size splitting, chunking is performed by an LLM:

1. `make_chunking_prompt()` builds a prompt that includes the full document text, the user's desired chunk size, and overlap percentage.
2. The LLM returns structured output conforming to the `Chunks` Pydantic model — a list of `Chunk` objects, each with `headline`, `summary`, and `original_text`.
3. Each `Chunk` is converted to a `Result` via `as_result()`, which concatenates headline + summary + original_text into `page_content`.

The model used is `config.chunking_model` (default: `gpt-4.1-nano`). Calls are retried with exponential backoff via `@retry(wait=wait)`.

### Embedding & storage (lines 149-162)

1. Previous collection is deleted (full re-ingestion on each upload).
2. All chunk texts are embedded via `get_embeddings()` from [`embeddings.py`](../app/embeddings.py).
3. Vectors, documents, and metadata are stored in ChromaDB.

Returns the total count of stored documents.

### Entry point

`ingest_files(file_paths, config)` orchestrates the full pipeline and returns `(num_documents, num_chunks)`.

---

## 7. Retrieval & Answer Pipeline

**File:** [`app/answer.py`](../app/answer.py)

This is the core RAG engine. It implements five retrieval techniques and an answer generation step, all configurable via `RAGConfig`.

### Pydantic models

| Model | Purpose |
|---|---|
| `Result` | A retrieved chunk: `page_content` + `metadata` |
| `RankOrder` | Structured output for reranking: ordered list of chunk IDs |
| `QueryVariants` | Structured output for multi-query: list of 3-4 reformulated queries |

### Core retrieval functions

#### `vector_search(question, config)` — line 60

Embeds the question via `get_embedding()`, queries ChromaDB for the top `retrieval_k` results.

#### `vector_search_with_distances(question, config)` — line 70

Same as above but also returns distance scores. Used by the Confidence-Gated strategy to decide whether retrieval quality is sufficient.

#### `keyword_search(query)` — line 89

Uses ChromaDB's built-in `query_texts` (which uses its internal tokenizer, not a true BM25 index). Returns up to 5 results. Falls back to empty list on error.

### Retrieval techniques

Each technique is toggled by a boolean in `RAGConfig`:

#### Query Rewriting (`config.query_rewriting`) — line 168

Rewrites the user's question into a search-optimised query, incorporating conversation history for context. Uses `config.answer_model`.

```
User question + conversation history
       │
       ▼
  LLM rewrites → short, refined search query
       │
       ▼
  vector_search(rewritten_query)
```

#### HyDE (`config.hyde`) — line 108

Hypothetical Document Embeddings. The LLM generates a hypothetical answer to the question, which is then used as the search query (its embedding is closer to relevant documents than the question itself).

```
User question
       │
       ▼
  LLM generates hypothetical answer paragraph
       │
       ▼
  vector_search(hypothetical_answer)
```

#### Multi-query Expansion (`config.multi_query`) — line 134

The LLM generates 3-4 alternative search queries approaching the question from different angles. Each variant is searched independently, results are deduplicated.

```
User question
       │
       ▼
  LLM generates 3-4 variant queries (structured output)
       │
       ▼
  vector_search(variant_1) ∪ vector_search(variant_2) ∪ ...
       │
       ▼
  Deduplicated results
```

#### BM25 Hybrid Search (`config.hybrid_search`) — line 89

Adds keyword-based retrieval results alongside vector search results. Useful for queries where exact keyword matches matter (e.g., product names, codes).

#### Reranking (`config.reranking`) — line 196

After all retrieval techniques have contributed their chunks, an LLM re-orders them by relevance. Uses `config.rerank_model` and structured output (`RankOrder`).

```
Merged chunks + question
       │
       ▼
  LLM assigns relevance order (structured output: list of chunk IDs)
       │
       ▼
  Chunks reordered by LLM-assigned relevance
```

### Retrieval orchestrator: `fetch_context()` — line 260

This is the main retrieval function used by the static pipeline and most strategies. It:

1. Always runs primary `vector_search(question)`
2. Conditionally runs each enabled technique (query rewriting, HyDE, multi-query, hybrid search)
3. Merges all chunk sets via `merge_chunks()` (deduplication by `page_content`)
4. Conditionally reranks the merged results
5. Truncates to `config.final_k` chunks

### Answer generation: `generate_answer()` — line 303

Builds the final prompt via `make_rag_messages()`:

```
System prompt (with retrieved context injected)
  + Conversation history
  + User question
       │
       ▼
  LLM generates answer (config.answer_model)
```

The system prompt template (`SYSTEM_PROMPT`, line 16) instructs the LLM to be accurate, relevant, and complete, and to say "I don't know" when appropriate.

### Static entry point: `answer_question()` — line 312

Combines `fetch_context()` + `generate_answer()`. This is the baseline strategy and is also used as a building block by the agentic strategies.

---

## 8. Agentic Strategies

**File:** [`app/strategies.py`](../app/strategies.py)

Four agentic strategies wrap the core pipeline from `answer.py`, adding varying degrees of adaptivity. All share the same signature: `(question, history, config) → (answer, chunks)`.

Detailed pattern descriptions are in [`knowledge-base/agentic-implementations.md`](agentic-implementations.md).

### Strategy 1: Static Pipeline

Delegates directly to `answer_question()` in `answer.py`. No wrapper logic — this is the baseline.

### Strategy 2: Corrective RAG — line 36

```
question → static_answer() → answer, chunks
                                  │
                                  ▼
                          score_answer() (LLM-as-judge)
                         accuracy ≥ 4 AND completeness ≥ 4 ?
                        /                                    \
                      YES                                     NO
                       │                                       │
                    return                          _refine_from_feedback()
                                                   → new query from judge feedback
                                                          │
                                                   fetch_context(refined_query)
                                                          │
                                                   merge + rerank + generate
                                                          │
                                                       return
```

Uses `score_answer()` from `evaluation/utils.py` — the same LLM-as-judge function used in the evaluation framework. Maximum cost: 2x the static pipeline.

### Strategy 3: Confidence-Gated — line 80

```
question → vector_search_with_distances()
                    │
                    ▼
           top_distance > 1.2 ? (threshold)
          /                      \
        NO                        YES (low confidence)
         │                          │
    rerank → generate      expand retrieval:
                             → rewrite_query + vector_search
                             → keyword_search (if hybrid enabled)
                             → merge + rerank + generate
```

No LLM calls for routing — branching is purely based on the vector distance score. The cheapest adaptive strategy.

### Strategy 4: Structured Decisions — line 120

```
question → fetch_context() → generate draft answer
                                      │
                                      ▼
                          LLM structured judge call:
                          {
                            sufficient: bool,
                            missing_info: str,
                            suggested_query: str
                          }
                                      │
                              sufficient?
                             /          \
                           YES           NO
                            │             │
                         return     fetch_context(suggested_query)
                                          │
                                   merge + rerank + regenerate
```

The `JudgeDecision` Pydantic model (line 114) ensures the LLM returns a structured response with exactly what's missing and a targeted follow-up query.

### Strategy 5: Budget-Capped Agent — line 180

```
question → Agent loop (max 3 turns):
    ┌─────────────────────────────────────┐
    │  LLM decides next action:           │
    │    - vector_search → observation    │
    │    - text_search   → observation    │
    │    - answer        → return         │
    │  (must answer on final turn)        │
    └─────────────────────────────────────┘
    After loop: rerank → generate → return
```

The `AgentAction` Pydantic model (line 174) has `thought`, `action`, and `query` fields. The controller LLM uses `config.answer_model`. The hard turn limit (`MAX_AGENT_TURNS = 3`) prevents runaway costs.

### Strategy dispatcher: `run_strategy()` — line 269

```python
STRATEGY_MAP = {
    "Static Pipeline": static_answer,
    "Corrective RAG": corrective_rag,
    "Confidence-Gated": confidence_gated,
    "Structured Decisions": structured_decisions,
    "Budget-Capped Agent": budget_capped_agent,
}
```

Looks up `config.strategy` in the map, falls back to `static_answer`.

---

## 9. Evaluation Framework

**Directory:** [`app/evaluation/`](../app/evaluation/)

A three-layer architecture for measuring RAG quality.

### Layer 1: Test definitions — [`evaluation/test.py`](../app/evaluation/test.py)

`TestQuestion` Pydantic model:

| Field | Type | Purpose |
|---|---|---|
| `question` | `str` | The question to ask the RAG system |
| `keywords` | `list[str]` | Keywords that should appear in the retrieved context |
| `reference_answer` | `str` | Ground-truth answer for LLM-as-judge comparison |
| `category` | `str` | Category label (e.g., `direct_fact`, `spanning`, `temporal`) |

Tests are loaded from a JSONL file (one JSON object per line) via `load_tests(file_path)`.

### Layer 2: Metrics — [`evaluation/utils.py`](../app/evaluation/utils.py)

#### Retrieval metrics

| Metric | Function | What it measures |
|---|---|---|
| **MRR** (Mean Reciprocal Rank) | `calculate_mrr()` | How early the first relevant chunk appears. For each keyword, 1/rank of the first chunk containing it. |
| **nDCG** (Normalised DCG) | `calculate_ndcg()` | Quality of the ranking. Binary relevance: does chunk contain the keyword? Accounts for position discount. |
| **Keyword Coverage** | Derived | Percentage of expected keywords found anywhere in the top-k results. |

All three are computed per-keyword, then averaged across all keywords for a test question.

#### Answer metrics: `score_answer()` — line 100

LLM-as-a-judge evaluation. Sends the question, generated answer, and reference answer to an LLM with instructions to score on three dimensions:

| Dimension | Scale | What it measures |
|---|---|---|
| **Accuracy** | 1-5 | Factual correctness vs. the reference answer |
| **Completeness** | 1-5 | Coverage of all relevant information |
| **Relevance** | 1-5 | Whether the answer directly addresses the question |

Returns an `AnswerEval` Pydantic model with `feedback`, `accuracy`, `completeness`, and `relevance` fields.

### Layer 3: Orchestration — [`evaluation/eval.py`](../app/evaluation/eval.py)

| Function | What it does |
|---|---|
| `evaluate_retrieval(test, config)` | Runs `run_strategy()`, scores retrieval with `run_retrieval_evaluation()` |
| `evaluate_answer(test, config)` | Runs `run_strategy()`, scores answer with `score_answer()` |
| `evaluate_all_retrieval(tests, config)` | Generator yielding `(test, RetrievalEval, progress)` for each test |
| `evaluate_all_answers(tests, config)` | Generator yielding `(test, AnswerEval, progress)` for each test |

The generators yield progress floats (0.0 to 1.0) consumed by Gradio's `gr.Progress()` for the progress bar in the UI.

**Key design point:** Evaluation runs through `run_strategy()`, meaning it evaluates the full configured pipeline — including whichever agentic strategy is selected. This lets users compare strategy performance on the same test suite.

---

## 10. Frontend / Gradio UI

**File:** [`app/app.py`](../app/app.py)

The UI is organised into two always-visible tabs.

### Tab 1: RAG Chat

Three collapsible accordion sections, all expanded on startup:

#### Section 1: RAG Setup (line 314)

| Row | Controls |
|---|---|
| **LLM Configuration** | 4 dropdowns: Embedding Model, Answer Model, Rerank Model, Chunking Model |
| **Generation Parameters** | 3 sliders: Temperature (0.0-2.0), Top-p (0.0-1.0), Max Tokens (256-4096) |
| **Retrieval Configuration** | 4 sliders: Retrieval K (5-50), Final K (3-20), Chunk Size (50-500), Overlap % (0-50) |
| **Techniques** | CheckboxGroup: Query Rewriting, Reranking, BM25 Hybrid Search, HyDE, Multi-query Expansion |
| **Strategy** | Radio buttons: Static Pipeline, Corrective RAG, Confidence-Gated, Structured Decisions, Budget-Capped Agent |

All 13 controls are collected into `setup_components` (line 388) and passed to `_build_config()` for every operation.

#### Section 2: RAG File Input (line 405)

- File upload widget (accepts `.pdf`, `.md`, `.zip`, multiple files)
- "Process & Ingest" button
- Status HTML display (success/error feedback)

#### Section 3: RAG Chat (line 424)

- Two-column layout:
  - Left: `gr.Chatbot` (message history) + text input
  - Right: Retrieved context display (Markdown)
- Message flow: `message.submit` → `add_user_message()` → `handle_chat()` → updates chatbot + context display

### Tab 2: RAG Evaluator

#### Row 1: Test Upload (line 457)

- Single `.jsonl` file upload
- On change: `handle_test_upload()` loads tests, shows category summary
- Test data stored in `gr.State` components (`test_file_state`, `test_list_state`)

#### Row 2: Evaluation Dashboard (line 475)

Two evaluation sections, each with a button + metrics HTML + bar chart:

| Section | Button | Metrics | Chart |
|---|---|---|---|
| **Retrieval Evaluation** | "Run Retrieval Evaluation" | MRR, nDCG, Keyword Coverage | Average MRR by Category |
| **Answer Evaluation** | "Run Answer Evaluation" | Accuracy, Completeness, Relevance | Average Accuracy by Category |

Both evaluation buttons pass `[test_file_state] + setup_components` as inputs, meaning evaluations respect the current RAG Setup configuration.

### Metric colour coding

Thresholds for the status indicators:

| Metric type | Green | Amber | Red |
|---|---|---|---|
| MRR / nDCG | ≥ 0.90 | ≥ 0.75 | < 0.75 |
| Coverage | ≥ 90% | ≥ 75% | < 75% |
| Answer scores | ≥ 4.5/5 | ≥ 4.0/5 | < 4.0/5 |

---

## 11. End-to-End Data Flow

### Flow A: Document Ingestion

```
User uploads files via Gradio
       │
       ▼
app.py: handle_file_upload()
       │  builds RAGConfig from UI state
       │
       ▼
ingest.py: ingest_files(file_paths, config)
       │
       ├─► validate_file()          reject unsupported formats
       ├─► read_uploaded_files()    PDF→MD conversion, ZIP extraction
       ├─► create_chunks()          LLM-based chunking (litellm → config.chunking_model)
       └─► embed_and_store()        embeddings.py → ChromaDB
                                     (OpenAI API or local sentence-transformers)
```

### Flow B: Chat Question

```
User types question in chatbot
       │
       ▼
app.py: add_user_message()  →  handle_chat()
       │                            │  builds RAGConfig from UI state
       │                            │
       ▼                            ▼
                            strategies.py: run_strategy(question, history, config)
                                    │
                                    ├─► "Static Pipeline"     → answer.py: answer_question()
                                    ├─► "Corrective RAG"      → corrective_rag()
                                    ├─► "Confidence-Gated"    → confidence_gated()
                                    ├─► "Structured Decisions" → structured_decisions()
                                    └─► "Budget-Capped Agent"  → budget_capped_agent()
                                            │
                                            │  (all strategies internally use)
                                            ▼
                                    answer.py: fetch_context()
                                        │
                                        ├─► vector_search()         embeddings.py → ChromaDB
                                        ├─► rewrite_query()         litellm → config.answer_model
                                        ├─► hyde_search()           litellm → config.answer_model
                                        ├─► multi_query_search()    litellm → config.answer_model
                                        ├─► keyword_search()        ChromaDB text query
                                        ├─► merge_chunks()          deduplication
                                        └─► rerank()                litellm → config.rerank_model
                                            │
                                            ▼
                                    answer.py: generate_answer()
                                        │  litellm → config.answer_model
                                        │
                                        ▼
                                    (answer, chunks) returned to UI
```

### Flow C: Evaluation

```
User uploads .jsonl test file → handle_test_upload() → tests loaded into State
       │
       ▼
User clicks "Run Retrieval Evaluation" or "Run Answer Evaluation"
       │
       ▼
app.py: run_retrieval_eval() / run_answer_eval()
       │  builds RAGConfig from UI state
       │  loads tests from state
       │
       ▼
evaluation/eval.py: evaluate_all_retrieval() / evaluate_all_answers()
       │
       │  For each test question:
       ├─► run_strategy(test.question, config)    ← full RAG pipeline
       │       │
       │       ▼
       ├─► Retrieval path:
       │       run_retrieval_evaluation(test, retrieved_docs, k)
       │           → MRR, nDCG, keyword_coverage
       │
       └─► Answer path:
               score_answer(question, generated_answer, reference_answer, model)
                   → accuracy, completeness, relevance (LLM-as-judge)
       │
       ▼
Aggregated metrics + per-category bar chart returned to UI
```

---

## 12. LLM Usage Map

Every LLM call in the system, where it happens, which model is used, and the framework that makes the call:

| Stage | File:Function | Framework | Model (config field) | Purpose |
|---|---|---|---|---|
| **Embedding (ingestion)** | `ingest.py:embed_and_store` → `embeddings.py:get_embeddings` | OpenAI SDK or sentence-transformers | `config.embedding_model` | Convert chunks to vectors for storage |
| **Embedding (retrieval)** | `answer.py:vector_search` → `embeddings.py:get_embedding` | OpenAI SDK or sentence-transformers | `config.embedding_model` | Convert query to vector for similarity search |
| **Chunking** | `ingest.py:chunk_document` | litellm | `config.chunking_model` | Split documents into semantic chunks (structured output) |
| **Query Rewriting** | `answer.py:rewrite_query` | litellm | `config.answer_model` | Refine user question for better retrieval |
| **HyDE** | `answer.py:generate_hypothetical_answer` | litellm | `config.answer_model` | Generate hypothetical answer for embedding-based retrieval |
| **Multi-query** | `answer.py:generate_query_variants` | litellm | `config.answer_model` | Generate 3-4 variant queries (structured output) |
| **Reranking** | `answer.py:rerank` | litellm | `config.rerank_model` | Reorder chunks by relevance (structured output) |
| **Answer Generation** | `answer.py:generate_answer` | litellm | `config.answer_model` | Generate the final answer from context |
| **Corrective RAG judge** | `strategies.py:corrective_rag` → `utils.py:score_answer` | litellm | `config.answer_model` | Judge answer quality for retry decision |
| **Corrective RAG refine** | `strategies.py:_refine_from_feedback` | litellm | `config.answer_model` | Generate refined query from judge feedback |
| **Structured judge** | `strategies.py:_structured_judge` | litellm | `config.answer_model` | Structured sufficiency check (Pydantic output) |
| **Agent controller** | `strategies.py:_agent_decide` | litellm | `config.answer_model` | Choose next action in ReAct loop (Pydantic output) |
| **Evaluation judge** | `utils.py:score_answer` | litellm | `config.answer_model` | Score generated answer vs. reference (LLM-as-judge) |

### Cost profile per strategy

Assuming all techniques enabled (worst case):

| Strategy | Embedding calls | litellm calls | Approximate cost multiplier |
|---|---|---|---|
| Static Pipeline | 1 query + N technique queries | rewrite + HyDE + multi-query + rerank + answer | 1x (baseline) |
| Corrective RAG | Same as static (×2 on retry) | Same as static + judge + (refine + re-retrieve on retry) | ~1.3x |
| Confidence-Gated | 1 (+ 1 on expansion) | rerank + answer (+ rewrite on expansion) | ~1.2x |
| Structured Decisions | Same as static (×2 on retry) | Same as static + structured judge + (retry on failure) | ~1.5x |
| Budget-Capped Agent | 1-3 per search action | 3 controller calls + retrieval + answer | ~2x |

---

## 13. Key Design Decisions

### Single `RAGConfig` propagated everywhere

Every function in the pipeline accepts a `RAGConfig` instance rather than individual parameters. This ensures consistency (the embedding model during ingestion matches retrieval) and makes it trivial to snapshot and compare configurations.

### litellm as the LLM gateway

All generation calls (everything except embeddings) go through `litellm.completion()`. This provides a unified interface across providers (OpenAI, Groq, Ollama, Anthropic, etc.) without changing application code. The model string format is `provider/model-name`.

### Lazy client initialisation

The OpenAI client in `embeddings.py` is created on first use, not at import time. This prevents `OpenAI()` from raising an error when the module is imported without an API key (e.g., when using only local models, or during Docker build smoke tests).

### Structured output via Pydantic

All LLM calls that need structured responses use Pydantic models as `response_format`:
- `Chunks` for chunking (headline, summary, original_text)
- `RankOrder` for reranking (ordered list of IDs)
- `QueryVariants` for multi-query (list of queries)
- `JudgeDecision` for structured decisions (sufficient, missing_info, suggested_query)
- `AgentAction` for budget-capped agent (thought, action, query)
- `AnswerEval` for evaluation (feedback, accuracy, completeness, relevance)

This eliminates fragile regex/JSON parsing and leverages litellm's built-in structured output support.

### Retry with exponential backoff

All LLM calls are wrapped with `@retry(wait=wait_exponential(multiplier=1, min=10, max=240))` from `tenacity`. This handles transient API failures (rate limits, timeouts) gracefully.

### Evaluation tests the real pipeline

The evaluation framework calls `run_strategy()`, not a simplified retrieval function. This means evaluation results reflect the actual configured pipeline, including the selected strategy, techniques, and models.

### Full re-ingestion on upload

`embed_and_store()` deletes the existing ChromaDB collection before inserting new documents. This is a deliberate simplification — there is no incremental ingestion or deduplication. Each "Process & Ingest" click replaces the entire knowledge base.
