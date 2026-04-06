"""Lightweight status reporting for RAG pipeline steps."""

from __future__ import annotations

from typing import Callable

StatusCallback = Callable[[str], None] | None


def report(on_status: StatusCallback, msg: str) -> None:
    """Report a status message if a callback is registered."""
    if on_status is not None:
        on_status(msg)


def count_retrieval_steps(config) -> int:
    """Estimate the number of pipeline steps for a single retrieval+answer cycle."""
    steps = 2  # vector_search + generate_answer (always present)
    if config.query_rewriting:
        steps += 1
    if config.hyde:
        steps += 1
    if config.multi_query:
        steps += 1
    if config.hybrid_search:
        steps += 1
    if config.reranking:
        steps += 1

    if config.strategy == "Corrective RAG":
        steps += 3
    elif config.strategy == "Confidence-Gated":
        steps += 2
    elif config.strategy == "Structured Decisions":
        steps += 3
    elif config.strategy == "Budget-Capped Agent":
        steps += 5

    return steps
