from __future__ import annotations

from typing import Generator

from config import RAGConfig
from evaluation.test import TestQuestion, load_tests
from evaluation.utils import AnswerEval, RetrievalEval, run_retrieval_evaluation, score_answer
from strategies import run_strategy


def evaluate_retrieval(
    test: TestQuestion, config: RAGConfig, k: int = 10
) -> RetrievalEval:
    _, retrieved_docs = run_strategy(test.question, config=config)
    return run_retrieval_evaluation(test, retrieved_docs, k)


def evaluate_answer(
    test: TestQuestion, config: RAGConfig
) -> tuple[AnswerEval, str, list]:
    generated_answer, retrieved_docs = run_strategy(test.question, config=config)
    answer_eval = score_answer(
        test.question,
        generated_answer,
        test.reference_answer,
        model=config.answer_model,
    )
    return answer_eval, generated_answer, retrieved_docs


def evaluate_all_retrieval(
    tests: list[TestQuestion], config: RAGConfig
) -> Generator[tuple[TestQuestion, RetrievalEval, float], None, None]:
    total = len(tests)
    for i, test in enumerate(tests):
        result = evaluate_retrieval(test, config)
        yield test, result, (i + 1) / total


def evaluate_all_answers(
    tests: list[TestQuestion], config: RAGConfig
) -> Generator[tuple[TestQuestion, AnswerEval, float], None, None]:
    total = len(tests)
    for i, test in enumerate(tests):
        result, _, _ = evaluate_answer(test, config)
        yield test, result, (i + 1) / total
