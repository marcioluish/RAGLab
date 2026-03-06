from __future__ import annotations

import math
from typing import Sequence

from litellm import completion
from pydantic import BaseModel, Field

from evaluation.test import TestQuestion


class RetrievalEval(BaseModel):
    """Evaluation metrics for retrieval performance."""

    mrr: float = Field(description="Mean Reciprocal Rank - average across all keywords")
    ndcg: float = Field(description="Normalized Discounted Cumulative Gain (binary relevance)")
    keywords_found: int = Field(description="Number of keywords found in top-k results")
    total_keywords: int = Field(description="Total number of keywords to find")
    keyword_coverage: float = Field(description="Percentage of keywords found")


class AnswerEval(BaseModel):
    """LLM-as-a-judge evaluation of answer quality."""

    feedback: str = Field(
        description=(
            "Concise feedback on the answer quality, comparing it to the reference answer "
            "and evaluating based on the retrieved context"
        )
    )
    accuracy: float = Field(
        description=(
            "How factually correct is the answer compared to the reference answer? "
            "1 (wrong) to 5 (ideal - perfectly accurate)."
        )
    )
    completeness: float = Field(
        description=(
            "How complete is the answer in addressing all aspects of the question? "
            "1 (very poor) to 5 (ideal - all information provided)."
        )
    )
    relevance: float = Field(
        description=(
            "How relevant is the answer to the specific question asked? "
            "1 (off-topic) to 5 (ideal - directly addresses question)."
        )
    )


def calculate_mrr(keyword: str, retrieved_docs: Sequence) -> float:
    keyword_lower = keyword.lower()
    for rank, doc in enumerate(retrieved_docs, start=1):
        if keyword_lower in doc.page_content.lower():
            return 1.0 / rank
    return 0.0


def calculate_dcg(relevances: Sequence[int], k: int) -> float:
    dcg = 0.0
    for i in range(min(k, len(relevances))):
        dcg += relevances[i] / math.log2(i + 2)
    return dcg


def calculate_ndcg(keyword: str, retrieved_docs: Sequence, k: int = 10) -> float:
    keyword_lower = keyword.lower()
    relevances = [
        1 if keyword_lower in doc.page_content.lower() else 0
        for doc in retrieved_docs[:k]
    ]
    dcg = calculate_dcg(relevances, k)
    ideal_relevances = sorted(relevances, reverse=True)
    idcg = calculate_dcg(ideal_relevances, k)
    return dcg / idcg if idcg > 0 else 0.0


def run_retrieval_evaluation(
    test: TestQuestion, retrieved_docs: Sequence, k: int = 10
) -> RetrievalEval:
    mrr_scores = [calculate_mrr(kw, retrieved_docs) for kw in test.keywords]
    avg_mrr = sum(mrr_scores) / len(mrr_scores) if mrr_scores else 0.0

    ndcg_scores = [calculate_ndcg(kw, retrieved_docs, k) for kw in test.keywords]
    avg_ndcg = sum(ndcg_scores) / len(ndcg_scores) if ndcg_scores else 0.0

    keywords_found = sum(1 for s in mrr_scores if s > 0)
    total_keywords = len(test.keywords)
    keyword_coverage = (keywords_found / total_keywords * 100) if total_keywords > 0 else 0.0

    return RetrievalEval(
        mrr=avg_mrr,
        ndcg=avg_ndcg,
        keywords_found=keywords_found,
        total_keywords=total_keywords,
        keyword_coverage=keyword_coverage,
    )


def score_answer(
    question: str, generated_answer: str, reference_answer: str, *, model: str
) -> AnswerEval:
    judge_messages = [
        {
            "role": "system",
            "content": (
                "You are an expert evaluator assessing the quality of answers. "
                "Evaluate the generated answer by comparing it to the reference answer. "
                "Only give 5/5 scores for perfect answers."
            ),
        },
        {
            "role": "user",
            "content": f"""Question:
{question}

Generated Answer:
{generated_answer}

Reference Answer:
{reference_answer}

Evaluate the generated answer on three dimensions:
1. Accuracy: How factually correct is it? If wrong, score must be 1.
2. Completeness: Does it cover all information from the reference answer?
3. Relevance: Does it directly answer the question without extra information?

Provide feedback and scores from 1 (very poor) to 5 (ideal).""",
        },
    ]
    response = completion(model=model, messages=judge_messages, response_format=AnswerEval)
    return AnswerEval.model_validate_json(response.choices[0].message.content)
