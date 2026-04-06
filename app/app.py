import json
from collections import defaultdict
from pathlib import Path

import gradio as gr
import pandas as pd
from dotenv import load_dotenv

from config import (
    EMBEDDING_MODELS,
    LLM_MODELS,
    RAGConfig,
    STRATEGIES,
    SUPPORTED_FILE_TYPES,
)
from evaluation.eval import evaluate_all_answers, evaluate_all_retrieval
from evaluation.test import TestQuestion, load_tests
from ingest import FileValidationError, ingest_files
from pipeline_status import count_retrieval_steps
from strategies import run_strategy

load_dotenv(override=True)

# ---------------------------------------------------------------------------
# Evaluation metric formatting (adapted from original evaluator.py)
# ---------------------------------------------------------------------------

MRR_GREEN, MRR_AMBER = 0.9, 0.75 # Mean Reciprocal Rank
NDCG_GREEN, NDCG_AMBER = 0.9, 0.75 # Normalized Discounted Cumulative Gain
COVERAGE_GREEN, COVERAGE_AMBER = 90.0, 75.0
ANSWER_GREEN, ANSWER_AMBER = 4.5, 4.0


def _get_color(value: float, metric_type: str) -> str:
    thresholds = {
        "mrr": (MRR_GREEN, MRR_AMBER),
        "ndcg": (NDCG_GREEN, NDCG_AMBER),
        "coverage": (COVERAGE_GREEN, COVERAGE_AMBER),
    }
    green, amber = thresholds.get(metric_type, (ANSWER_GREEN, ANSWER_AMBER))
    if value >= green:
        return "green"
    if value >= amber:
        return "orange"
    return "red"


def _metric_html(
    label: str, value: float, metric_type: str, *, is_pct: bool = False, score_fmt: bool = False
) -> str:
    color = _get_color(value, metric_type)
    if is_pct:
        val_str = f"{value:.1f}%"
    elif score_fmt:
        val_str = f"{value:.2f}/5"
    else:
        val_str = f"{value:.4f}"
    return (
        f'<div style="margin:10px 0;padding:15px;background:#f5f5f5;border-radius:8px;'
        f'border-left:5px solid {color};">'
        f'<div style="font-size:14px;color:#666;margin-bottom:5px;">{label}</div>'
        f'<div style="font-size:28px;font-weight:bold;color:{color};">{val_str}</div></div>'
    )


# ---------------------------------------------------------------------------
# Build RAGConfig from UI state
# ---------------------------------------------------------------------------

def _build_config(
    embedding_model,
    answer_model,
    rerank_model,
    chunking_model,
    temperature,
    top_p,
    max_tokens,
    retrieval_k,
    final_k,
    chunk_size,
    chunk_overlap_pct,
    techniques,
    strategy,
) -> RAGConfig:
    return RAGConfig(
        embedding_model=embedding_model,
        answer_model=answer_model,
        rerank_model=rerank_model,
        chunking_model=chunking_model,
        temperature=temperature,
        top_p=top_p,
        max_tokens=int(max_tokens),
        retrieval_k=int(retrieval_k),
        final_k=int(final_k),
        chunk_size=int(chunk_size),
        chunk_overlap_pct=int(chunk_overlap_pct),
        query_rewriting="Query Rewriting" in techniques,
        reranking="Reranking" in techniques,
        hybrid_search="BM25 Hybrid Search" in techniques,
        hyde="HyDE" in techniques,
        multi_query="Multi-query Expansion" in techniques,
        strategy=strategy,
    )


# All UI components that feed into _build_config, in order
SETUP_COMPONENT_KEYS = [
    "embedding_model",
    "answer_model",
    "rerank_model",
    "chunking_model",
    "temperature",
    "top_p",
    "max_tokens",
    "retrieval_k",
    "final_k",
    "chunk_size",
    "chunk_overlap_pct",
    "techniques",
    "strategy",
]


# ---------------------------------------------------------------------------
# Chat handlers
# ---------------------------------------------------------------------------

def format_context(context):
    result = "<h2 style='color: #ff7800;'>Relevant Context</h2>\n\n"
    for doc in context:
        source = doc.metadata.get("source", "unknown")
        result += f"<span style='color: #ff7800;'>Source: {source}</span>\n\n"
        result += doc.page_content + "\n\n"
    return result


def handle_chat(history, *setup_values, progress=gr.Progress()):
    if not history:
        return history, "*No messages yet*"
    last_message = history[-1]["content"]
    prior = history[:-1]
    config = _build_config(*setup_values)

    total_steps = count_retrieval_steps(config)
    step = [0]

    def on_status(msg):
        step[0] += 1
        progress(min(step[0] / total_steps, 0.99), desc=msg)

    try:
        answer, context = run_strategy(
            last_message, prior, config, on_status=on_status,
        )
    except Exception as e:
        answer = f"Error: {e}"
        context = []
    history.append({"role": "assistant", "content": answer})
    return history, format_context(context) if context else "*No context retrieved*"


def add_user_message(message, history):
    if not message.strip():
        return "", history
    return "", history + [{"role": "user", "content": message}]


# ---------------------------------------------------------------------------
# File upload handler
# ---------------------------------------------------------------------------

def handle_file_upload(files, *setup_values, progress=gr.Progress()):
    if not files:
        return "No files selected."
    config = _build_config(*setup_values)
    file_paths = [f.name if hasattr(f, "name") else str(f) for f in files]

    def on_status(msg):
        progress(0, desc=msg)

    try:
        num_docs, num_chunks = ingest_files(file_paths, config, on_status=on_status)
        return (
            f"<div style='padding:15px;background:#d4edda;border-radius:8px;border:1px solid #c3e6cb;'>"
            f"<b>Ingestion complete:</b> {num_docs} document(s) processed into {num_chunks} chunks.</div>"
        )
    except FileValidationError as e:
        return (
            f"<div style='padding:15px;background:#f8d7da;border-radius:8px;border:1px solid #f5c6cb;'>"
            f"<b>Error:</b> {e}</div>"
        )
    except Exception as e:
        return (
            f"<div style='padding:15px;background:#f8d7da;border-radius:8px;border:1px solid #f5c6cb;'>"
            f"<b>Error:</b> {e}</div>"
        )


# ---------------------------------------------------------------------------
# Test file upload handler
# ---------------------------------------------------------------------------

def handle_test_upload(file):
    if file is None:
        return "No file selected.", gr.update(), gr.update()
    file_path = file.name if hasattr(file, "name") else str(file)
    try:
        tests = load_tests(file_path)
        categories = defaultdict(int)
        for t in tests:
            categories[t.category] += 1
        cat_summary = ", ".join(f"{cat}: {cnt}" for cat, cnt in sorted(categories.items()))
        preview = (
            f"<div style='padding:15px;background:#d4edda;border-radius:8px;border:1px solid #c3e6cb;'>"
            f"<b>Loaded {len(tests)} tests.</b> Categories: {cat_summary}</div>"
        )
        return preview, file_path, tests
    except Exception as e:
        return (
            f"<div style='padding:15px;background:#f8d7da;border-radius:8px;border:1px solid #f5c6cb;'>"
            f"<b>Error loading tests:</b> {e}</div>"
        ), None, []


# ---------------------------------------------------------------------------
# Evaluation runners
# ---------------------------------------------------------------------------

def run_retrieval_eval(test_file_path, *setup_values, progress=gr.Progress()):
    if not test_file_path:
        return "<div style='color:red;padding:10px;'>Upload a test file first.</div>", pd.DataFrame()
    config = _build_config(*setup_values)
    tests = load_tests(test_file_path)

    total_mrr = total_ndcg = total_coverage = 0.0
    category_mrr = defaultdict(list)
    count = 0

    def on_status(msg):
        progress(count / len(tests), desc=f"Test {count + 1}/{len(tests)}: {msg}")

    for test, result, prog_value in evaluate_all_retrieval(tests, config, on_status=on_status):
        count += 1
        total_mrr += result.mrr
        total_ndcg += result.ndcg
        total_coverage += result.keyword_coverage
        category_mrr[test.category].append(result.mrr)
        progress(prog_value, desc=f"Test {count}/{len(tests)} complete")

    avg_mrr = total_mrr / count
    avg_ndcg = total_ndcg / count
    avg_coverage = total_coverage / count

    html = (
        '<div style="padding:0;">'
        + _metric_html("Mean Reciprocal Rank (MRR)", avg_mrr, "mrr")
        + _metric_html("Normalized DCG (nDCG)", avg_ndcg, "ndcg")
        + _metric_html("Keyword Coverage", avg_coverage, "coverage", is_pct=True)
        + f'<div style="margin-top:20px;padding:10px;background:#d4edda;border-radius:5px;'
        f'text-align:center;border:1px solid #c3e6cb;">'
        f'<span style="font-size:14px;color:#155724;font-weight:bold;">'
        f"Evaluation Complete: {count} tests</span></div></div>"
    )

    cat_data = [
        {"Category": cat, "Average MRR": sum(scores) / len(scores)}
        for cat, scores in category_mrr.items()
    ]
    return html, pd.DataFrame(cat_data)


def run_answer_eval(test_file_path, *setup_values, progress=gr.Progress()):
    if not test_file_path:
        return "<div style='color:red;padding:10px;'>Upload a test file first.</div>", pd.DataFrame()
    config = _build_config(*setup_values)
    tests = load_tests(test_file_path)

    total_acc = total_comp = total_rel = 0.0
    category_acc = defaultdict(list)
    count = 0

    def on_status(msg):
        progress(count / len(tests), desc=f"Test {count + 1}/{len(tests)}: {msg}")

    for test, result, prog_value in evaluate_all_answers(tests, config, on_status=on_status):
        count += 1
        total_acc += result.accuracy
        total_comp += result.completeness
        total_rel += result.relevance
        category_acc[test.category].append(result.accuracy)
        progress(prog_value, desc=f"Test {count}/{len(tests)} complete")

    avg_acc = total_acc / count
    avg_comp = total_comp / count
    avg_rel = total_rel / count

    html = (
        '<div style="padding:0;">'
        + _metric_html("Accuracy", avg_acc, "accuracy", score_fmt=True)
        + _metric_html("Completeness", avg_comp, "completeness", score_fmt=True)
        + _metric_html("Relevance", avg_rel, "relevance", score_fmt=True)
        + f'<div style="margin-top:20px;padding:10px;background:#d4edda;border-radius:5px;'
        f'text-align:center;border:1px solid #c3e6cb;">'
        f'<span style="font-size:14px;color:#155724;font-weight:bold;">'
        f"Evaluation Complete: {count} tests</span></div></div>"
    )

    cat_data = [
        {"Category": cat, "Average Accuracy": sum(scores) / len(scores)}
        for cat, scores in category_acc.items()
    ]
    return html, pd.DataFrame(cat_data)


# ---------------------------------------------------------------------------
# Main UI
# ---------------------------------------------------------------------------

def main():
    theme = gr.themes.Soft(font=["Inter", "system-ui", "sans-serif"])

    with gr.Blocks(title="RAGLab") as ui:
        gr.Markdown("# RAGLab — Configurable RAG Workbench")

        # Shared state for evaluation test file
        test_file_state = gr.State(value=None)
        test_list_state = gr.State(value=[])

        # ===================================================================
        # TAB 1: RAG Chat
        # ===================================================================
        with gr.Tab("RAG Chat"):

            # --- Section 1: RAG Setup ---
            with gr.Accordion("RAG Setup", open=True):
                gr.Markdown("### LLM Configuration")
                with gr.Row():
                    embedding_model = gr.Dropdown(
                        choices=EMBEDDING_MODELS,
                        value="text-embedding-3-large",
                        label="Embedding Model",
                    )
                    answer_model = gr.Dropdown(
                        choices=LLM_MODELS,
                        value="openai/gpt-4.1-mini",
                        label="Answer Model",
                    )
                    rerank_model = gr.Dropdown(
                        choices=LLM_MODELS,
                        value="openai/gpt-4.1-nano",
                        label="Rerank Model",
                    )
                    chunking_model = gr.Dropdown(
                        choices=LLM_MODELS,
                        value="openai/gpt-4.1-nano",
                        label="Chunking Model",
                    )

                gr.Markdown("### Generation Parameters")
                with gr.Row():
                    temperature = gr.Slider(
                        minimum=0.0, maximum=2.0, value=0.7, step=0.1, label="Temperature"
                    )
                    top_p = gr.Slider(
                        minimum=0.0, maximum=1.0, value=1.0, step=0.05, label="Top-p"
                    )
                    max_tokens = gr.Slider(
                        minimum=256, maximum=4096, value=1024, step=128, label="Max Tokens"
                    )

                gr.Markdown("### Retrieval Configuration")
                with gr.Row():
                    retrieval_k = gr.Slider(
                        minimum=5, maximum=50, value=20, step=1, label="Retrieval K"
                    )
                    final_k = gr.Slider(
                        minimum=3, maximum=20, value=10, step=1, label="Final K"
                    )
                    chunk_size = gr.Slider(
                        minimum=50, maximum=500, value=100, step=10, label="Chunk Size (chars)"
                    )
                    chunk_overlap_pct = gr.Slider(
                        minimum=0, maximum=50, value=25, step=5, label="Overlap %"
                    )

                gr.Markdown("### Techniques")
                with gr.Row():
                    techniques = gr.CheckboxGroup(
                        choices=[
                            "Query Rewriting",
                            "Reranking",
                            "BM25 Hybrid Search",
                            "HyDE",
                            "Multi-query Expansion",
                        ],
                        value=["Query Rewriting", "Reranking"],
                        label="RAG Techniques",
                    )

                gr.Markdown("### Retrieval Strategy")
                with gr.Row():
                    strategy = gr.Radio(
                        choices=STRATEGIES,
                        value="Static Pipeline",
                        label="Strategy",
                    )

            # Collect all setup components in order for _build_config
            setup_components = [
                embedding_model,
                answer_model,
                rerank_model,
                chunking_model,
                temperature,
                top_p,
                max_tokens,
                retrieval_k,
                final_k,
                chunk_size,
                chunk_overlap_pct,
                techniques,
                strategy,
            ]

            # --- Section 2: RAG File Input ---
            with gr.Accordion("RAG File Input", open=True):
                with gr.Row():
                    file_input = gr.File(
                        label="Upload Documents (.pdf, .md, .zip)",
                        file_types=[".pdf", ".md", ".zip"],
                        file_count="multiple",
                    )
                    upload_btn = gr.Button("Process & Ingest", variant="primary")
                upload_status = gr.HTML(
                    value="<div style='padding:10px;color:#999;'>Upload files and click 'Process & Ingest'.</div>"
                )

            upload_btn.click(
                fn=handle_file_upload,
                inputs=[file_input] + setup_components,
                outputs=[upload_status],
            )

            # --- Section 3: RAG Chat ---
            with gr.Accordion("RAG Chat", open=True):
                with gr.Row():
                    with gr.Column(scale=1):
                        chatbot = gr.Chatbot(
                            label="Conversation",
                            height=500,
                        )
                        message = gr.Textbox(
                            placeholder="Ask a question about your documents...",
                            show_label=False,
                        )
                    with gr.Column(scale=1):
                        context_display = gr.Markdown(
                            value="*Retrieved context will appear here*",
                            label="Retrieved Context",
                        )

            message.submit(
                add_user_message, inputs=[message, chatbot], outputs=[message, chatbot]
            ).then(
                handle_chat,
                inputs=[chatbot] + setup_components,
                outputs=[chatbot, context_display],
            )

        # ===================================================================
        # TAB 2: RAG Evaluator
        # ===================================================================
        with gr.Tab("RAG Evaluator"):

            # --- Row 1: Test Upload ---
            gr.Markdown("### Test Suite Upload")
            with gr.Row():
                test_file_input = gr.File(
                    label="Upload Test File (.jsonl)",
                    file_types=[".jsonl"],
                    file_count="single",
                )
            test_upload_status = gr.HTML(
                value="<div style='padding:10px;color:#999;'>Upload a .jsonl test file to begin.</div>"
            )

            test_file_input.change(
                fn=handle_test_upload,
                inputs=[test_file_input],
                outputs=[test_upload_status, test_file_state, test_list_state],
            )

            # --- Row 2: Evaluation Dashboard ---
            gr.Markdown("### Retrieval Evaluation")
            retrieval_eval_btn = gr.Button("Run Retrieval Evaluation", variant="primary", size="lg")
            with gr.Row():
                with gr.Column(scale=1):
                    retrieval_metrics_html = gr.HTML(
                        "<div style='padding:20px;text-align:center;color:#999;'>"
                        "Click 'Run Retrieval Evaluation' to start</div>"
                    )
                with gr.Column(scale=1):
                    retrieval_chart = gr.BarPlot(
                        x="Category",
                        y="Average MRR",
                        title="Average MRR by Category",
                        y_lim=[0, 1],
                        height=400,
                    )

            gr.Markdown("### Answer Evaluation")
            answer_eval_btn = gr.Button("Run Answer Evaluation", variant="primary", size="lg")
            with gr.Row():
                with gr.Column(scale=1):
                    answer_metrics_html = gr.HTML(
                        "<div style='padding:20px;text-align:center;color:#999;'>"
                        "Click 'Run Answer Evaluation' to start</div>"
                    )
                with gr.Column(scale=1):
                    answer_chart = gr.BarPlot(
                        x="Category",
                        y="Average Accuracy",
                        title="Average Accuracy by Category",
                        y_lim=[1, 5],
                        height=400,
                    )

            retrieval_eval_btn.click(
                fn=run_retrieval_eval,
                inputs=[test_file_state] + setup_components,
                outputs=[retrieval_metrics_html, retrieval_chart],
            )
            answer_eval_btn.click(
                fn=run_answer_eval,
                inputs=[test_file_state] + setup_components,
                outputs=[answer_metrics_html, answer_chart],
            )

    ui.launch(server_name="0.0.0.0", server_port=7860, theme=theme)


if __name__ == "__main__":
    main()
