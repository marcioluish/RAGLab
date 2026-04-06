"""Four agentic retrieval strategies that wrap the core answer.py pipeline."""

from __future__ import annotations

import json

from litellm import completion
from pydantic import BaseModel, Field
from tenacity import retry, wait_exponential

from answer import (
    Result,
    answer_question as static_answer,
    fetch_context,
    generate_answer,
    keyword_search,
    make_rag_messages,
    merge_chunks,
    rerank,
    rewrite_query,
    vector_search,
    vector_search_with_distances,
)
from config import RAGConfig
from evaluation.utils import AnswerEval, score_answer
from pipeline_status import StatusCallback, report

wait = wait_exponential(multiplier=1, min=10, max=240)

CONFIDENCE_DISTANCE_THRESHOLD = 1.2


# ---------------------------------------------------------------------------
# Strategy 1: Corrective RAG
# ---------------------------------------------------------------------------

def corrective_rag(
    question: str,
    history: list[dict] | None = None,
    config: RAGConfig | None = None,
    on_status: StatusCallback = None,
) -> tuple[str, list[Result]]:
    """Run static pipeline, judge the result, retry once if quality is insufficient."""
    config = config or RAGConfig()
    answer, chunks = static_answer(question, history, config, on_status=on_status)

    report(on_status, "Judging answer quality...")
    context_text = "\n\n".join(c.page_content for c in chunks) or "No context."
    evaluation = score_answer(question, answer, context_text, model=config.answer_model)

    if evaluation.accuracy >= 4 and evaluation.completeness >= 4:
        return answer, chunks

    report(on_status, "Refining query from feedback...")
    refined_query = _refine_from_feedback(question, evaluation.feedback, config)
    report(on_status, "Re-retrieving with refined query...")
    extra_chunks = fetch_context(refined_query, history, config, on_status=on_status)
    merged = merge_chunks(chunks, extra_chunks)
    if config.reranking:
        report(on_status, "Reranking merged results...")
        merged = rerank(question, merged, config)
    final_chunks = merged[: config.final_k]
    report(on_status, "Generating improved answer...")
    retry_answer = generate_answer(question, history, final_chunks, config)
    return retry_answer, final_chunks


@retry(wait=wait)
def _refine_from_feedback(question: str, feedback: str, config: RAGConfig) -> str:
    prompt = f"""\
A user asked: {question}
The answer was judged with this feedback: {feedback}

Write a short, targeted search query to find the missing information.
Respond ONLY with the query, nothing else."""
    response = completion(
        model=config.answer_model,
        messages=[{"role": "user", "content": prompt}],
    )
    return response.choices[0].message.content


# ---------------------------------------------------------------------------
# Strategy 2: Confidence-Gated Retrieval
# ---------------------------------------------------------------------------

def confidence_gated(
    question: str,
    history: list[dict] | None = None,
    config: RAGConfig | None = None,
    on_status: StatusCallback = None,
) -> tuple[str, list[Result]]:
    """Use retrieval distance scores to decide whether to expand retrieval."""
    config = config or RAGConfig()
    report(on_status, "Searching with confidence scoring...")
    chunks, distances = vector_search_with_distances(question, config, on_status=on_status)

    top_distance = distances[0] if distances else float("inf")
    needs_expansion = top_distance > CONFIDENCE_DISTANCE_THRESHOLD

    if needs_expansion:
        report(on_status, "Low confidence — expanding retrieval...")
        if config.query_rewriting:
            report(on_status, "Rewriting query for expansion...")
            rewritten = rewrite_query(question, history, config)
            extra_vector = vector_search(rewritten, config, on_status=on_status)
            chunks = merge_chunks(chunks, extra_vector)

        if config.hybrid_search:
            report(on_status, "Running keyword search...")
            extra_keyword = keyword_search(question)
            chunks = merge_chunks(chunks, extra_keyword)

    if config.reranking and chunks:
        report(on_status, "Reranking results...")
        chunks = rerank(question, chunks, config)

    final_chunks = chunks[: config.final_k]
    report(on_status, "Generating answer...")
    answer = generate_answer(question, history, final_chunks, config)
    return answer, final_chunks


# ---------------------------------------------------------------------------
# Strategy 3: Structured Decisions
# ---------------------------------------------------------------------------

class JudgeDecision(BaseModel):
    sufficient: bool = Field(description="Whether the current context is sufficient to answer the question")
    missing_info: str = Field(description="What specific information is missing, if any")
    suggested_query: str = Field(description="A short search query to find the missing information")


def structured_decisions(
    question: str,
    history: list[dict] | None = None,
    config: RAGConfig | None = None,
    on_status: StatusCallback = None,
) -> tuple[str, list[Result]]:
    """Run static pipeline, ask LLM a structured question, do one targeted retry if needed."""
    config = config or RAGConfig()
    chunks = fetch_context(question, history, config, on_status=on_status)
    report(on_status, "Generating draft answer...")
    answer = generate_answer(question, history, chunks, config)

    report(on_status, "Running structured sufficiency judge...")
    decision = _structured_judge(question, answer, chunks, config)

    if decision.sufficient:
        return answer, chunks

    report(on_status, "Retrieving missing information...")
    extra_chunks = fetch_context(decision.suggested_query, history, config, on_status=on_status)
    merged = merge_chunks(chunks, extra_chunks)
    if config.reranking:
        report(on_status, "Reranking merged results...")
        merged = rerank(question, merged, config)
    final_chunks = merged[: config.final_k]
    report(on_status, "Generating refined answer...")
    refined_answer = generate_answer(question, history, final_chunks, config)
    return refined_answer, final_chunks


@retry(wait=wait)
def _structured_judge(
    question: str, answer: str, chunks: list[Result], config: RAGConfig
) -> JudgeDecision:
    context_summary = "\n".join(
        f"- {c.metadata.get('source', 'unknown')}: {c.page_content[:200]}..."
        for c in chunks[:5]
    )
    prompt = f"""\
Question: {question}
Generated answer: {answer}
Available context sources:
{context_summary}

Is the context sufficient to fully answer the question? If not, what is missing and what should we search for?"""
    response = completion(
        model=config.answer_model,
        messages=[{"role": "user", "content": prompt}],
        response_format=JudgeDecision,
    )
    return JudgeDecision.model_validate_json(response.choices[0].message.content)


# ---------------------------------------------------------------------------
# Strategy 4: Budget-Capped Agent (max 3 turns)
# ---------------------------------------------------------------------------

MAX_AGENT_TURNS = 3


class AgentAction(BaseModel):
    thought: str = Field(description="Brief reasoning about what to do next")
    action: str = Field(description="One of: vector_search, text_search, answer")
    query: str = Field(description="Search query or answer text")


def budget_capped_agent(
    question: str,
    history: list[dict] | None = None,
    config: RAGConfig | None = None,
    on_status: StatusCallback = None,
) -> tuple[str, list[Result]]:
    """Lightweight ReAct loop (max 3 turns) with vector_search and text_search tools."""
    config = config or RAGConfig()
    all_chunks: list[Result] = []
    observations: list[str] = []

    for turn in range(MAX_AGENT_TURNS):
        report(on_status, f"Agent turn {turn + 1}/{MAX_AGENT_TURNS}: deciding action...")
        action = _agent_decide(question, observations, turn, config)

        if action.action == "answer":
            if config.reranking and all_chunks:
                report(on_status, "Reranking results...")
                all_chunks = rerank(question, all_chunks, config)
            final_chunks = all_chunks[: config.final_k]
            if final_chunks:
                report(on_status, "Generating final answer...")
                answer = generate_answer(question, history, final_chunks, config)
            else:
                answer = action.query
            return answer, final_chunks

        elif action.action == "vector_search":
            report(on_status, f"Agent turn {turn + 1}: vector search...")
            new_chunks = vector_search(action.query, config, on_status=on_status)
            all_chunks = merge_chunks(all_chunks, new_chunks)
            observations.append(
                f"Turn {turn + 1}: vector_search('{action.query}') → {len(new_chunks)} chunks"
            )

        elif action.action == "text_search":
            report(on_status, f"Agent turn {turn + 1}: keyword search...")
            new_chunks = keyword_search(action.query)
            all_chunks = merge_chunks(all_chunks, new_chunks)
            observations.append(
                f"Turn {turn + 1}: text_search('{action.query}') → {len(new_chunks)} chunks"
            )

        else:
            observations.append(f"Turn {turn + 1}: Unknown action '{action.action}', skipping.")

    if config.reranking and all_chunks:
        report(on_status, "Reranking results...")
        all_chunks = rerank(question, all_chunks, config)
    final_chunks = all_chunks[: config.final_k]
    report(on_status, "Generating answer...")
    answer = generate_answer(question, history, final_chunks, config)
    return answer, final_chunks


@retry(wait=wait)
def _agent_decide(
    question: str, observations: list[str], turn: int, config: RAGConfig
) -> AgentAction:
    obs_text = "\n".join(observations) if observations else "No observations yet."
    prompt = f"""\
You are a retrieval agent. Decide the next action to answer the user's question.

Question: {question}
Turn: {turn + 1} of {MAX_AGENT_TURNS}
Previous observations:
{obs_text}

Available actions:
- vector_search: semantic search. Provide a search query.
- text_search: keyword search. Provide a single keyword.
- answer: generate the final answer. Provide the answer text based on retrieved context.

On the last turn you MUST choose "answer".
If you already have sufficient context, choose "answer" early."""
    response = completion(
        model=config.answer_model,
        messages=[{"role": "user", "content": prompt}],
        response_format=AgentAction,
    )
    return AgentAction.model_validate_json(response.choices[0].message.content)


# ---------------------------------------------------------------------------
# Strategy dispatcher
# ---------------------------------------------------------------------------

STRATEGY_MAP = {
    "Static Pipeline": static_answer,
    "Corrective RAG": corrective_rag,
    "Confidence-Gated": confidence_gated,
    "Structured Decisions": structured_decisions,
    "Budget-Capped Agent": budget_capped_agent,
}


def run_strategy(
    question: str,
    history: list[dict] | None = None,
    config: RAGConfig | None = None,
    on_status: StatusCallback = None,
) -> tuple[str, list[Result]]:
    """Dispatch to the configured strategy."""
    config = config or RAGConfig()
    handler = STRATEGY_MAP.get(config.strategy, static_answer)
    return handler(question, history, config, on_status=on_status)
