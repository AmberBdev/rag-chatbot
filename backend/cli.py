"""CLI for the knowledge-graph RAG chatbot: status, ask, chat, build-pages."""

from __future__ import annotations

import sys
from collections.abc import Iterator
from contextlib import contextmanager

import typer

from rag.chain import RAGChatbot, RAGResponse, StreamEvent
from rag.citations import format_citations_text
from rag.config import QUERY_MODES, QueryMode, Settings
from rag.kg.engine import KGEngine, missing_storage_files
from rag.kg.pages import load_chunk_pages
from rag.kg.retriever import KGRetriever
from rag.providers import provider_summary
from rag.utils import setup_logging

app = typer.Typer(
    name="rag-cli",
    help="Chatbot hỏi–đáp trên knowledge graph (LightRAG + OpenRouter).",
    no_args_is_help=True,
)

_MODE_HELP = "Kiểu truy xuất LightRAG: " + " | ".join(QUERY_MODES) + "."


def _load_settings(mode: QueryMode | None = None, top_k: int | None = None) -> Settings:
    overrides: dict[str, object] = {}
    if mode is not None:
        overrides["kg_query_mode"] = mode
    if top_k is not None:
        overrides["kg_chunk_top_k"] = top_k
    settings = Settings(**overrides)
    setup_logging(settings.log_level)
    return settings


def _fail(exc: Exception) -> typer.Exit:
    typer.secho(f"[Lỗi] {exc}", fg=typer.colors.RED, err=True)
    return typer.Exit(code=1)


@contextmanager
def _bot(settings: Settings) -> Iterator[RAGChatbot]:
    """Open the knowledge graph, yield a chatbot, always release the engine."""
    engine = KGEngine(settings)
    typer.echo("Đang nạp knowledge graph vào bộ nhớ…", err=True)
    engine.start()
    try:
        retriever = KGRetriever(
            engine, mode=settings.kg_query_mode, chunk_top_k=settings.kg_chunk_top_k
        )
        yield RAGChatbot(settings, retriever=retriever)
    finally:
        engine.close()


def _print_stream(events: Iterator[StreamEvent]) -> RAGResponse | None:
    final: RAGResponse | None = None
    for event in events:
        if event.type == "token":
            sys.stdout.write(event.token)
            sys.stdout.flush()
        elif event.type == "done":
            final = event.response
    typer.echo("")
    return final


def _print_sources(response: RAGResponse | None) -> None:
    if response is None:
        return
    citations = format_citations_text(response.citations)
    if citations:
        typer.echo("\n" + citations)
    if response.entities:
        names = ", ".join(entity.name for entity in response.entities)
        typer.secho(f"Thực thể liên quan: {names}", fg=typer.colors.BLUE)


@app.command()
def status() -> None:
    """Hiển thị cấu hình và trạng thái knowledge graph."""
    try:
        settings = _load_settings()
        summary = provider_summary(settings)
        typer.echo(f"Provider        : {summary['provider']} ({summary['base_url']})")
        typer.echo(f"LLM trả lời     : {summary['llm_model']}")
        typer.echo(f"LLM keyword     : {summary['keyword_llm_model']}")
        typer.echo(
            f"Embedding (KG)  : {summary['kg_embedding_model']} "
            f"({summary['kg_embedding_dim']} chiều)"
        )
        typer.echo(f"Query mode      : {summary['kg_query_mode']}")
        typer.echo(f"KG working dir  : {summary['kg_working_dir']}")
        missing = missing_storage_files(settings.kg_working_dir)
        if missing:
            typer.secho("KG sẵn sàng     : Chưa (thiếu " + ", ".join(missing) + ")", fg="yellow")
            return
        engine = KGEngine(settings)
        engine.start()
        try:
            stats = engine.stats()
        finally:
            engine.close()
        typer.echo("KG sẵn sàng     : Có")
        typer.echo(
            f"Tài liệu / Chunk: {stats['doc_count']} / {stats['chunk_count']} "
            f"(có số trang: {len(engine.chunk_pages)})"
        )
        typer.echo(f"Thực thể / Quan hệ: {stats['entity_count']} / {stats['relation_count']}")
    except Exception as exc:
        raise _fail(exc) from exc


@app.command("build-pages")
def build_pages(
    force: bool = typer.Option(False, "--force", help="Tính lại kể cả khi cache còn hợp lệ."),
) -> None:
    """Tính số trang cho từng chunk của KG (chunk_pages.json)."""
    try:
        settings = _load_settings()
        mapping = load_chunk_pages(settings.kg_working_dir, rebuild=force)
        typer.secho(f"Đã có số trang cho {len(mapping)} chunk.", fg=typer.colors.GREEN)
    except Exception as exc:
        raise _fail(exc) from exc


@app.command()
def ask(
    question: str = typer.Argument(..., help="Câu hỏi cần tra cứu trong tài liệu."),
    mode: QueryMode | None = typer.Option(None, "--mode", "-m", help=_MODE_HELP),
    top_k: int | None = typer.Option(
        None, "--top-k", "-k", min=1, max=50, help="Số chunk ngữ cảnh."
    ),
    no_stream: bool = typer.Option(False, "--no-stream", help="Tắt streaming."),
) -> None:
    """Hỏi một câu và in câu trả lời kèm nguồn trích dẫn."""
    try:
        settings = _load_settings(mode, top_k)
        with _bot(settings) as bot:
            if no_stream:
                response = bot.ask(question, session_id="cli_single")
                typer.echo(response.answer)
            else:
                response = _print_stream(bot.stream(question, session_id="cli_single"))
            _print_sources(response)
    except Exception as exc:
        raise _fail(exc) from exc


@app.command()
def chat(
    mode: QueryMode | None = typer.Option(None, "--mode", "-m", help=_MODE_HELP),
    session: str = typer.Option(
        "cli_default", "--session", help="Session ID cho bộ nhớ hội thoại."
    ),
) -> None:
    """Hội thoại nhiều lượt (nhớ các lượt gần nhất; lệnh /clear, /status, /exit)."""
    try:
        settings = _load_settings(mode)
        with _bot(settings) as bot:
            typer.secho(
                f"KG Chat [{settings.openrouter_llm_model} | mode={settings.kg_query_mode}]",
                fg=typer.colors.CYAN,
                bold=True,
            )
            typer.echo("Lệnh hỗ trợ: /clear (xóa lịch sử), /status, /exit\n")
            _chat_loop(bot, settings, session)
    except Exception as exc:
        raise _fail(exc) from exc


def _chat_loop(bot: RAGChatbot, settings: Settings, session: str) -> None:
    while True:
        prompt = f"[Nhớ {bot.turn_count(session)}/{settings.max_history_turns}] Bạn: "
        try:
            user_input = input(prompt).strip()
        except (EOFError, KeyboardInterrupt):
            typer.echo("\nTạm biệt!")
            return
        command = user_input.lower()
        if not user_input:
            continue
        if command in {"/exit", "/quit", "exit", "quit"}:
            typer.echo("Tạm biệt!")
            return
        if command == "/clear":
            bot.clear_history(session)
            typer.secho("Đã xóa lịch sử hội thoại.", fg=typer.colors.YELLOW)
            continue
        if command == "/status":
            typer.echo(
                f"Session={session} | Đang nhớ "
                f"{bot.turn_count(session)}/{settings.max_history_turns} lượt"
            )
            continue
        typer.secho("Bot: ", fg=typer.colors.GREEN, nl=False)
        try:
            _print_sources(_print_stream(bot.stream(user_input, session_id=session)))
            typer.echo("")
        except Exception as exc:
            typer.echo("")
            typer.secho(f"[Lỗi] {exc}", fg=typer.colors.RED, err=True)


if __name__ == "__main__":
    app()
