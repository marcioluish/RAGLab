# Model Loading in Docker

Decision document covering how sentence-transformers models are loaded inside RAGLab's Docker container, memory usage, persistence, and GPU support.

---

## How sentence-transformers Loads Models

When a user selects a `local/*` embedding model in the UI, the following sequence occurs inside the Docker container:

### Step 1: Download from Hugging Face Hub

`SentenceTransformer("all-MiniLM-L6-v2")` resolves the model identifier against the Hugging Face Hub and downloads the weight files (`.safetensors` or `.bin`), tokenizer configuration, and model config to the local cache directory.

- **Cache location:** `~/.cache/huggingface/hub/` (inside the container, this is `/root/.cache/huggingface/hub/`)
- **First download:** 10-60 seconds depending on model size and network speed
- **Subsequent loads:** Skipped entirely — files are read from the local cache

### Step 2: Load weights into RAM

PyTorch reads the weight files from disk and creates float32 tensors in memory. The model is composed of the transformer backbone (encoder layers, attention heads) plus a pooling layer.

- Tensors are stored as contiguous float32 arrays in the process's virtual memory
- The tokenizer (WordPiece or SentencePiece) is also loaded into memory — relatively small (~1-5MB)
- Total RAM usage = weight file size expanded to float32 + PyTorch overhead + tokenizer

### Step 3: Device placement

By default, all tensors are placed on **CPU**. The `python:3.11-slim` Docker image has no CUDA drivers or GPU access, so `torch.cuda.is_available()` returns `False` and PyTorch defaults to CPU automatically.

### Step 4: Caching in process memory

RAGLab caches loaded models in a module-level dictionary (`_st_models` in `embeddings.py`). Once loaded, a model stays in memory for the lifetime of the Python process. If the user switches between two local models, both are cached — there is no eviction.

---

## RAM Usage by Model

| Model | Parameters | Disk Size | Approximate RAM | Embedding Dimensions |
|---|---|---|---|---|
| `all-MiniLM-L6-v2` | 22M | ~25 MB | ~90 MB | 384 |
| `all-MiniLM-L12-v2` | 33M | ~33 MB | ~130 MB | 384 |
| `all-mpnet-base-v2` | 109M | ~110 MB | ~420 MB | 768 |
| `BAAI/bge-small-en-v1.5` | 33M | ~33 MB | ~130 MB | 384 |
| `BAAI/bge-base-en-v1.5` | 109M | ~110 MB | ~420 MB | 768 |

RAM is significantly larger than disk because:
- Weights are stored on disk in compressed/quantized formats but loaded as float32 in memory
- PyTorch allocates additional buffers for attention computation, positional embeddings, and layer normalization
- The tokenizer loads its full vocabulary into memory

If a user loads multiple local models in one session, memory accumulates. Two base-size models (e.g., `all-mpnet-base-v2` + `bge-base-en-v1.5`) would use ~840 MB combined.

---

## Docker Volume for Persistence

### Problem

Without persistence, every container restart triggers a full re-download of model weights from Hugging Face Hub. For a base-size model, this is ~110 MB and takes 10-30 seconds.

### Solution

A named Docker volume (`hf_cache`) is mapped to the Hugging Face cache directory inside the container:

```yaml
# docker-compose.yml
services:
  app:
    volumes:
      - hf_cache:/root/.cache/huggingface

volumes:
  hf_cache:
```

### Benefits

- Models survive container rebuilds, restarts, and image updates
- Eliminates the first-use download delay after container recreation
- The volume grows incrementally — only new models add to its size
- No code changes required; sentence-transformers uses this path by default

### Considerations

- The volume can grow to several GB if many models are cached
- To clear the cache: `docker volume rm raglab_hf_cache`
- Alternatively, set the `HF_HOME` environment variable to control the cache location

---

## GPU Support: Changes Needed

RAGLab currently runs all local embedding inference on CPU. Below is the complete list of changes required to enable GPU support.

### Change 1: Dockerfile base image

Replace the CPU-only Python image with a CUDA-enabled image:

```dockerfile
# Before
FROM python:3.11-slim

# After — use NVIDIA CUDA runtime image
FROM nvidia/cuda:12.4.1-runtime-ubuntu22.04

# Install Python 3.11 manually
RUN apt-get update && apt-get install -y python3.11 python3-pip && \
    ln -sf /usr/bin/python3.11 /usr/bin/python
```

Alternatively, use a multi-stage build to keep the final image smaller.

### Change 2: PyTorch with CUDA support

The default `pip install torch` installs CPU-only PyTorch. For GPU support:

```txt
# requirements.txt — replace default torch with CUDA-enabled version
--extra-index-url https://download.pytorch.org/whl/cu124
torch
sentence-transformers>=3.0.0
```

This adds ~2.5 GB to the Docker image size.

### Change 3: GPU passthrough in docker-compose.yml

Docker must be configured to pass the host GPU into the container:

```yaml
services:
  app:
    deploy:
      resources:
        reservations:
          devices:
            - driver: nvidia
              count: 1
              capabilities: [gpu]
```

Requires the [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html) installed on the host.

### Change 4: Device detection in embeddings.py

Update the model loading code to detect and use GPU when available:

```python
import torch

def _get_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"

def _get_st_model(model_name: str, on_status=None):
    real_name = model_name[len(LOCAL_EMBEDDING_PREFIX):]
    if real_name not in _st_models:
        device = _get_device()
        report(on_status, f"Loading local embedding model: {real_name} (on {device})...")
        from sentence_transformers import SentenceTransformer
        _st_models[real_name] = SentenceTransformer(real_name, device=device)
    return _st_models[real_name]
```

### Change 5 (optional): Explicit device control via environment variable

Allow operators to override device selection without code changes:

```bash
# .env
EMBEDDING_DEVICE=cuda   # or "cpu" to force CPU even when GPU is available
```

```python
import os

def _get_device() -> str:
    override = os.environ.get("EMBEDDING_DEVICE")
    if override:
        return override
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"
```

### Change 6 (optional): Add HF_HOME to .env.example

Document the cache location for users who want to customise it:

```bash
# .env.example
HF_HOME=/app/data/hf_cache   # Custom Hugging Face cache directory
```

---

## When GPU Is Advantageous

### By pipeline stage

| Pipeline Stage | Framework | Runs Locally? | GPU Benefit |
|---|---|---|---|
| **Embedding (ingestion)** | sentence-transformers | Yes (local models) | Yes — batch encoding of hundreds of chunks |
| **Embedding (retrieval)** | sentence-transformers | Yes (local models) | Minimal — single query encoded per search |
| **Embedding (API models)** | OpenAI SDK | No (API call) | None — computation is remote |
| **Chunking** | litellm → API | No (API call) | None |
| **Query rewriting** | litellm → API | No (API call) | None |
| **HyDE generation** | litellm → API | No (API call) | None |
| **Multi-query expansion** | litellm → API | No (API call) | None |
| **Reranking** | litellm → API | No (API call) | None |
| **Answer generation** | litellm → API | No (API call) | None |
| **LLM-as-judge scoring** | litellm → API | No (API call) | None |

**Key insight:** With the current architecture, GPU only benefits local embedding models (sentence-transformers). All generation/reasoning calls go through litellm to remote APIs — GPU has no effect on those.

**Exception:** If a user configures litellm to route to a local Ollama instance (e.g., `ollama/llama3`), then GPU would benefit those calls as well. However, that is an Ollama-level configuration, not a RAGLab code change.

### By model size

| Model Size | Parameters | CPU Performance | GPU Advantage | Recommendation |
|---|---|---|---|---|
| **Small** | < 50M (MiniLM-L6, bge-small) | ~10 ms/query, ~200 ms/100 chunks | Negligible (overhead of data transfer to GPU may negate speedup) | CPU is sufficient |
| **Medium** | 50-200M (mpnet-base, bge-base) | ~25 ms/query, ~800 ms/100 chunks | 2-4x faster for batch ingestion | GPU helpful for large ingestions (100+ documents) |
| **Large** | 200M-1B (e5-large, gte-large, instructor) | ~80 ms/query, ~3 s/100 chunks | 5-10x faster | GPU recommended |
| **Very large** | > 1B (LLM-based embeddings) | ~500 ms/query, impractical for batches | Required for usable performance | GPU required |
| **> 3B parameters** | (Mistral-embed, LLaMA-based) | Impractically slow on CPU | Required | GPU required; CPU not viable |

### By operation type

| Operation | Volume | CPU Viable? | GPU Impact |
|---|---|---|---|
| **Single query embedding** (chat retrieval) | 1 text | Yes, for all models under ~1B | Minimal — latency dominated by API calls elsewhere in the pipeline |
| **Batch embedding** (document ingestion) | 50-500 chunks | Yes, for small models; slow for medium+ | Significant — 2-10x speedup depending on model size and batch size |
| **Evaluation suite** (N tests × retrieval) | N queries | Yes, for small models | Moderate — cumulative savings across many queries |

### Summary

For the models currently available in RAGLab (22M to 109M parameters), **CPU is sufficient for typical usage**. GPU becomes a meaningful advantage only when:

1. Ingesting large document sets (100+ chunks) with medium-size models (mpnet-base, bge-base)
2. Running evaluation suites with many test cases
3. Adding larger embedding models (> 200M parameters) to the curated model list

The Docker image size increase (~2.5 GB for CUDA PyTorch) and infrastructure requirements (NVIDIA Container Toolkit, compatible GPU) are not justified for the current small/medium model lineup unless the user's workload involves frequent large-batch ingestion.
