"""Evaluation script measuring Hit Rate@K (semantic/keyword/hybrid), correctness, refusal rate, and latency."""

from __future__ import annotations

import argparse
import json
import statistics
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from rag.chain import RAGChatbot
from rag.config import Settings
from rag.prompts import NOT_FOUND_MESSAGE
from rag.retriever import build_retriever
from rag.utils import setup_logging

REFUSAL_MARKERS = (
    "không tìm thấy thông tin",
    "không được tìm thấy trong tài liệu",
    "khong tim thay thong tin",
    "could not find this information",
    "not found in the document",
    "not mentioned in the provided",
    "no information in the provided",
    "cannot find this information",
    "do not have",
    "không có thông tin",
)


@dataclass
class ModeEvalResult:
    mode: str
    llm_model: str
    embedding_model: str
    hit_rate_semantic: float
    hit_rate_keyword: float
    hit_rate_hybrid: float
    answer_correctness: float | None
    refusal_rate: float | None
    avg_retrieval_ms: float
    avg_e2e_s: float | None
    memory_5_turns_ok: bool | None


def load_questions(path: Path) -> list[dict]:
    items: list[dict] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                items.append(json.loads(line))
    return items


def _is_hit(docs, expected_source: str | None, expected_page: int | None) -> bool:
    if not expected_source:
        return False
    for doc in docs:
        src = str(doc.metadata.get("source", ""))
        page = int(doc.metadata.get("page", -1))
        if src == expected_source and (expected_page is None or page == expected_page):
            return True
    return False


def _is_refusal(answer: str) -> bool:
    low = answer.lower()
    if NOT_FOUND_MESSAGE.lower() in low:
        return True
    return any(marker in low for marker in REFUSAL_MARKERS)


def _keyword_match_ok(answer: str, expected_keywords: list[str]) -> bool:
    if not expected_keywords:
        return True
    low = answer.lower()
    hits = sum(1 for kw in expected_keywords if kw.lower() in low)
    return hits >= max(1, (len(expected_keywords) + 1) // 2)


def evaluate_mode(
    mode: Literal["api", "local"],
    questions: list[dict],
    *,
    retrieval_only: bool = False,
) -> ModeEvalResult:
    settings = Settings(mode=mode)
    in_scope = [q for q in questions if q.get("in_scope", True)]
    out_of_scope = [q for q in questions if not q.get("in_scope", True)]

    hit_rates: dict[str, float] = {}
    retrieval_latencies: list[float] = []

    for rmode in ("semantic", "keyword", "hybrid"):
        retriever = build_retriever(settings, retrieval_mode=rmode)
        hits = 0
        for item in in_scope:
            t0 = time.perf_counter()
            docs = retriever.invoke(item["question"])
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            if rmode == "hybrid":
                retrieval_latencies.append(elapsed_ms)
            if _is_hit(docs, item.get("expected_source"), item.get("expected_page")):
                hits += 1
        hit_rates[rmode] = hits / max(1, len(in_scope))

    answer_correctness: float | None = None
    refusal_rate: float | None = None
    avg_e2e_s: float | None = None
    memory_ok: bool | None = None

    if not retrieval_only:
        bot = RAGChatbot(settings, retrieval_mode="hybrid", check_local=(mode == "local"))
        correct = 0
        e2e_times: list[float] = []

        for item in in_scope:
            t0 = time.perf_counter()
            resp = bot.ask(item["question"], session_id=f"eval_in_{item['id']}")
            e2e_times.append(time.perf_counter() - t0)
            if _keyword_match_ok(resp.answer, item.get("expected_keywords") or []):
                correct += 1

        refused = 0
        for item in out_of_scope:
            t0 = time.perf_counter()
            resp = bot.ask(item["question"], session_id=f"eval_out_{item['id']}")
            e2e_times.append(time.perf_counter() - t0)
            if _is_refusal(resp.answer):
                refused += 1

        # Multi-turn 7-turn memory check
        session = "eval_memory_7"
        for i in range(1, 8):
            bot.ask(f"What is WAFFLED? (turn {i})", session_id=session)
        memory_ok = bot.turn_count(session) == settings.max_history_turns

        answer_correctness = correct / max(1, len(in_scope))
        refusal_rate = refused / max(1, len(out_of_scope))
        avg_e2e_s = statistics.mean(e2e_times) if e2e_times else 0.0

    return ModeEvalResult(
        mode=mode,
        llm_model=settings.active_llm_model,
        embedding_model=settings.active_embedding_model,
        hit_rate_semantic=hit_rates["semantic"],
        hit_rate_keyword=hit_rates["keyword"],
        hit_rate_hybrid=hit_rates["hybrid"],
        answer_correctness=answer_correctness,
        refusal_rate=refusal_rate,
        avg_retrieval_ms=statistics.mean(retrieval_latencies) if retrieval_latencies else 0.0,
        avg_e2e_s=avg_e2e_s,
        memory_5_turns_ok=memory_ok,
    )


def render_report(results: list[ModeEvalResult], total_questions: int) -> str:
    lines = [
        "# Báo cáo đánh giá RAG PDF Chatbot",
        "",
        f"- Tổng số câu hỏi đánh giá: **{total_questions}**",
        "",
        "## So sánh API vs Local",
        "",
        "| Mode | LLM | Embedding | Hit@K Semantic | Hit@K Keyword | Hit@K Hybrid | Correctness | Refusal Rate | Retrieval (ms) | E2E (s) | 5-Turn Memory |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|:---:|",
    ]
    for r in results:
        corr = f"{r.answer_correctness:.1%}" if r.answer_correctness is not None else "—"
        ref = f"{r.refusal_rate:.1%}" if r.refusal_rate is not None else "—"
        e2e = f"{r.avg_e2e_s:.2f}" if r.avg_e2e_s is not None else "—"
        mem = "✅" if r.memory_5_turns_ok else ("❌" if r.memory_5_turns_ok is False else "—")
        lines.append(
            f"| {r.mode} | `{r.llm_model}` | `{r.embedding_model}` | "
            f"{r.hit_rate_semantic:.1%} | {r.hit_rate_keyword:.1%} | {r.hit_rate_hybrid:.1%} | "
            f"{corr} | {ref} | {r.avg_retrieval_ms:.1f} | {e2e} | {mem} |"
        )
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run RAG evaluation and generate eval/report.md")
    parser.add_argument("--questions", type=Path, default=Path("eval/questions.jsonl"))
    parser.add_argument("--output", type=Path, default=Path("eval/report.md"))
    parser.add_argument("--mode", choices=["api", "local", "both"], default="api")
    parser.add_argument("--retrieval-only", action="store_true", help="Only benchmark retrieval Hit@K.")
    args = parser.parse_args()

    setup_logging("INFO")
    questions = load_questions(args.questions)
    modes: list[Literal["api", "local"]] = ["api", "local"] if args.mode == "both" else [args.mode]

    results: list[ModeEvalResult] = []
    for m in modes:
        results.append(evaluate_mode(m, questions, retrieval_only=args.retrieval_only))

    report = render_report(results, len(questions))
    args.output.write_text(report, encoding="utf-8")
    print(report)
    print(f"Đã lưu báo cáo tại: {args.output}")


if __name__ == "__main__":
    main()
