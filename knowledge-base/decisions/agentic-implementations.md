# Agentic Retrieval Patterns

Four retrieval strategies that sit between a fully static RAG pipeline and a fully autonomous ReAct agent. Each adds a degree of adaptivity while keeping cost and latency under control.

---

## 1. Corrective RAG (CRAG)

### Description

Run the static pipeline end-to-end, then judge the answer. If quality is insufficient, use the judge's feedback to refine the query and retry once.

### Flow

```
question → static pipeline → answer
                                ↓
                        judge: good enough?
                       /              \
                     yes               no
                      ↓                ↓
                   return       refine query from
                                judge feedback
                                     ↓
                                retrieve + regenerate
                                     ↓
                                  return
```

### Cost

~1.3x average relative to static. Most questions pass on the first try; only low-quality answers trigger the retry.

### When to Use

- Production systems where you want a safety net without high cost.
- When most questions are answerable with a single retrieval pass but occasional misses need catching.

### Advantages

- Minimal added complexity (~30 lines of wrapper code).
- The judge feedback provides targeted guidance for the retry query.
- Worst-case cost is bounded at 2x the static pipeline.

### Disadvantages

- Only one retry — cannot handle multi-hop questions requiring iterative refinement.
- Judge reliability affects overall quality; false positives let bad answers through.

---

## 2. Confidence-Gated Retrieval

### Description

Use retrieval distance scores (from the vector database) to decide programmatically whether to expand retrieval. No LLM calls for routing decisions.

### Flow

```
question → vector_search → check distance scores
                              ↓
                    high confidence (close match)?
                   /                               \
                 yes                                 no
                  ↓                                   ↓
              rerank → generate                rewrite query + hybrid search
                                                      ↓
                                               merge → rerank → generate
```

### Cost

~1.2x average. For easy questions (most of them), identical to static. For hard questions, roughly 2x. Zero LLM calls for routing decisions.

### When to Use

- When retrieval quality is the main bottleneck.
- When you want adaptive behavior without any routing overhead.
- Good for high-throughput scenarios where extra LLM calls for routing are too expensive.

### Advantages

- No LLM routing cost — branching is deterministic based on distance scores.
- Naturally adapts: easy questions stay cheap, hard questions get more effort.
- Simple to tune via the distance threshold parameter.

### Disadvantages

- Distance scores are an imperfect proxy for retrieval quality.
- No self-evaluation of the final answer — only retrieval quality is gated.
- Cannot discover that retrieved documents are irrelevant (only that they are distant).

---

## 3. Structured Decisions

### Description

Run the static pipeline, then ask the LLM a structured yes/no question: "Is this context sufficient?" If not, the LLM also provides what's missing and a suggested follow-up query.

### Flow

```
question → retrieve → rerank → generate draft answer
                                        ↓
                            structured judge call:
                            {
                              "sufficient": true/false,
                              "missing_info": "...",
                              "suggested_query": "..."
                            }
                                  ↓
                         sufficient? → return
                         not sufficient? → targeted search
                                              ↓
                                          merge → rerank → regenerate → return
```

### Cost

~1.5x average. Static pipeline + 1 cheap structured judge call + conditionally 1 more retrieval pass.

### When to Use

- Best quality/cost ratio overall.
- When you want the agent's key insight (knowing what's missing) without the ReAct loop complexity.
- Good for domains where questions vary in difficulty.

### Advantages

- The LLM identifies exactly what's missing and suggests a targeted query.
- Deterministic control flow — the LLM only answers questions, not route actions.
- Structured output (Pydantic model) eliminates parsing issues.
- One correction cycle handles most quality gaps.

### Disadvantages

- Still limited to one retry cycle.
- The quality of the suggested query depends on the LLM's understanding of the gap.
- Adds one LLM call even for perfect first-pass answers.

---

## 4. Budget-Capped Agent

### Description

A lightweight ReAct loop with a hard turn limit (3 turns). The LLM chooses between vector_search and text_search on each turn, then produces a final answer.

### Flow

```
question → Agent loop (max 3 turns):
    Turn 1: LLM decides → vector_search("...") → observation
    Turn 2: LLM decides → text_search("...") → observation
    Turn 3: LLM decides → answer (must answer on last turn)
→ return
```

### Cost

~2x average. 3 controller calls (using a cheap nano model) + retrieval + generation.

### When to Use

- When you want agent-style flexibility (tool selection, adaptive queries) with bounded cost.
- Good for questions that benefit from hybrid retrieval (vector + keyword).
- When the full ReAct agent (15+ turns) is too expensive.

### Advantages

- Agent can adaptively choose between search modalities.
- Hard turn limit prevents runaway costs.
- Uses a cheap controller model (gpt-4.1-nano) for routing decisions.
- More flexible than the static patterns above.

### Disadvantages

- Still has the ReAct parsing overhead (structured output mitigates this).
- 3 turns may not be enough for complex multi-hop questions.
- Non-deterministic — same question can take different paths on different runs.
- More complex implementation than the other three patterns.

---

## Comparison Summary

| Pattern              | Cost vs Static | Answer Quality Gain     | Complexity | Deterministic |
|----------------------|---------------|------------------------|------------|---------------|
| Corrective RAG       | ~1.3x avg     | Catches worst failures  | Low        | Yes           |
| Confidence-Gated     | ~1.2x avg     | Better retrieval        | Low        | Yes           |
| Structured Decisions | ~1.5x avg     | Targeted refinement     | Medium     | Yes           |
| Budget-Capped Agent  | ~2x avg       | Adaptive search         | Medium     | No            |
