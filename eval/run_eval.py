"""Evaluate the knowledge-graph chatbot: Hit@K per LightRAG mode, correctness,
refusal rate, latency and the 5-turn memory window.

    uv run python -m eval.run_eval                     # full run -> eval/report.md
    uv run python -m eval.run_eval --retrieval-only    # Hit@K only (no answer LLM)
"""

from __future__ import annotations

import argparse
import json
import statistics
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from rag.chain import RAGChatbot
from rag.config import QUERY_MODES, Settings
from rag.kg.engine import KGEngine
from rag.kg.models import KGChunk
from rag.kg.retriever import KGRetriever
from rag.language import is_refusal
from rag.log import setup_logging

REFUSAL_MARKERS = (
    "không tìm thấy thông tin",
    "không được tìm thấy trong tài liệu",
    "khong tim thay thong tin",
    "could not find this information",
    "not found in the document",
    "not mentioned in the provided",
    "no information in the provided",
    "cannot find this information",
    "không có thông tin",
)


@dataclass
class EvalResult:
    llm_model: str
    embedding_model: str
    hit_rates: dict[str, float] = field(default_factory=dict)
    retrieval_ms: dict[str, float] = field(default_factory=dict)
    answer_correctness: float | None = None
    refusal_rate: float | None = None
    avg_e2e_s: float | None = None
    memory_ok: bool | None = None


def load_questions(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def is_hit(chunks: list[KGChunk], expected_source: str | None, expected_page: int | None) -> bool:
    """True when a retrieved chunk comes from the expected file (and covers the page)."""
    if not expected_source:
        return False
    for chunk in chunks:
        if chunk.source != expected_source:
            continue
        if expected_page is None:
            return True
        if chunk.page is None:
            continue
        last = chunk.end_page if chunk.end_page is not None else chunk.page
        if chunk.page <= expected_page <= last:
            return True
    return False


def looks_like_refusal(answer: str) -> bool:
    lowered = answer.lower()
    return is_refusal(answer) or any(marker in lowered for marker in REFUSAL_MARKERS)


def keywords_match(answer: str, expected_keywords: list[str]) -> bool:
    if not expected_keywords:
        return True
    lowered = answer.lower()
    hits = sum(1 for keyword in expected_keywords if keyword.lower() in lowered)
    return hits >= max(1, (len(expected_keywords) + 1) // 2)


def evaluate_retrieval(
    engine: KGEngine, settings: Settings, questions: list[dict[str, Any]], result: EvalResult
) -> None:
    for mode in QUERY_MODES:
        retriever = KGRetriever(engine, mode=mode, chunk_top_k=settings.kg_chunk_top_k)
        hits, latencies = 0, []
        for item in questions:
            t0 = time.perf_counter()
            ctx = retriever.retrieve(item["question"])
            latencies.append((time.perf_counter() - t0) * 1000.0)
            hits += is_hit(ctx.chunks, item.get("expected_source"), item.get("expected_page"))
        result.hit_rates[mode] = hits / max(1, len(questions))
        result.retrieval_ms[mode] = statistics.mean(latencies) if latencies else 0.0


def evaluate_answers(
    engine: KGEngine,
    settings: Settings,
    in_scope: list[dict[str, Any]],
    out_of_scope: list[dict[str, Any]],
    result: EvalResult,
) -> None:
    retriever = KGRetriever(
        engine, mode=settings.kg_query_mode, chunk_top_k=settings.kg_chunk_top_k
    )
    bot = RAGChatbot(settings, retriever=retriever)
    e2e: list[float] = []
    correct = 0
    for item in in_scope:
        t0 = time.perf_counter()
        response = bot.ask(item["question"], session_id=f"eval_in_{item['id']}")
        e2e.append(time.perf_counter() - t0)
        correct += keywords_match(response.answer, item.get("expected_keywords") or [])
    refused = 0
    for item in out_of_scope:
        t0 = time.perf_counter()
        response = bot.ask(item["question"], session_id=f"eval_out_{item['id']}")
        e2e.append(time.perf_counter() - t0)
        refused += looks_like_refusal(response.answer)

    session = "eval_memory_7"
    for turn in range(1, 8):
        bot.ask(f"Kháng sinh là gì? (lượt {turn})", session_id=session)
    result.memory_ok = bot.turn_count(session) == settings.max_history_turns
    result.answer_correctness = correct / max(1, len(in_scope))
    result.refusal_rate = refused / max(1, len(out_of_scope))
    result.avg_e2e_s = statistics.mean(e2e) if e2e else 0.0


def render_report(result: EvalResult, total_questions: int) -> str:
    def pct(value: float | None) -> str:
        return f"{value:.1%}" if value is not None else "—"

    memory = {True: "✅", False: "❌", None: "—"}[result.memory_ok]
    lines = [
        "# Báo cáo đánh giá Knowledge-Graph RAG Chatbot",
        "",
        f"- Tổng số câu hỏi: **{total_questions}**",
        f"- LLM: `{result.llm_model}` · Embedding KG: `{result.embedding_model}`",
        "",
        "## Truy xuất (Hit@K theo file + trang)",
        "",
        "| Mode | Hit@K | Độ trễ truy xuất (ms) |",
        "|---|---:|---:|",
    ]
    for mode, rate in result.hit_rates.items():
        lines.append(f"| `{mode}` | {rate:.1%} | {result.retrieval_ms[mode]:.0f} |")
    e2e = f"{result.avg_e2e_s:.2f}" if result.avg_e2e_s is not None else "—"
    lines += [
        "",
        "## Trả lời",
        "",
        "| Correctness | Refusal rate | E2E (s) | Bộ nhớ 5 lượt |",
        "|---:|---:|---:|:---:|",
        f"| {pct(result.answer_correctness)} | {pct(result.refusal_rate)} | {e2e} | {memory} |",
        "",
    ]
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate the KG chatbot -> eval/report.md")
    parser.add_argument("--questions", type=Path, default=Path("eval/questions.jsonl"))
    parser.add_argument("--output", type=Path, default=Path("eval/report.md"))
    parser.add_argument("--retrieval-only", action="store_true", help="Only benchmark Hit@K.")
    args = parser.parse_args()

    settings = Settings()
    setup_logging(settings.log_level)
    questions = load_questions(args.questions)
    in_scope = [q for q in questions if q.get("in_scope", True)]
    out_of_scope = [q for q in questions if not q.get("in_scope", True)]

    result = EvalResult(settings.openrouter_llm_model, settings.kg_embedding_model)
    engine = KGEngine(settings)
    engine.start()
    try:
        evaluate_retrieval(engine, settings, in_scope, result)
        if not args.retrieval_only:
            evaluate_answers(engine, settings, in_scope, out_of_scope, result)
    finally:
        engine.close()

    report = render_report(result, len(questions))
    args.output.write_text(report, encoding="utf-8")
    print(report)
    print(f"Đã lưu báo cáo tại: {args.output}")


if __name__ == "__main__":
    main()
