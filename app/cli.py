"""CLI entrypoint for the RAG PDF Chatbot (ingest, ask, chat, status)."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Literal, Optional

import typer

from rag.chain import RAGChatbot
from rag.citations import format_citations_text
from rag.config import Settings
from rag.ingestion import ingest_pdfs
from rag.providers import ProviderError, provider_summary
from rag.utils import setup_logging
from rag.vectorstore import VectorStoreNotReadyError, get_store_stats

app = typer.Typer(
    name="rag-cli",
    help="Chatbot RAG trả lời từ file PDF (LangChain – API & Local mode).",
    no_args_is_help=True,
)


def _load_settings(
    mode: Optional[str] = None,
    provider: Optional[str] = None,
    pdf_dir: Optional[Path] = None,
    retrieval: Optional[str] = None,
) -> Settings:
    overrides: dict[str, object] = {}
    if mode is not None:
        overrides["mode"] = mode
    if provider is not None:
        overrides["api_provider"] = provider
    if pdf_dir is not None:
        overrides["pdf_dir"] = pdf_dir
    if retrieval is not None:
        overrides["retrieval_mode"] = retrieval
    settings = Settings(**overrides)
    setup_logging(settings.log_level)
    return settings


def _print_friendly_error(exc: Exception) -> None:
    typer.secho(f"[Lỗi] {exc}", fg=typer.colors.RED, err=True)


@app.command()
def status(
    mode: Optional[Literal["api", "local"]] = typer.Option(
        None, "--mode", "-m", help="Ghi đè MODE (api | local)."
    ),
    provider: Optional[Literal["openai", "anthropic", "google"]] = typer.Option(
        None, "--provider", "-p", help="Ghi đè API_PROVIDER (google=Gemini Free | openai | anthropic)."
    ),
) -> None:
    """Hiển thị cấu hình hiện tại và trạng thái index của collection."""
    try:
        settings = _load_settings(mode=mode, provider=provider)
        summary = provider_summary(settings)
        stats = get_store_stats(settings)
        typer.echo(f"Mode           : {summary['mode']} ({summary['backend']})")
        typer.echo(f"LLM model      : {summary['llm_model']}")
        typer.echo(f"Embedding model: {summary['embedding_model']}")
        typer.echo(f"Collection ID  : {stats['collection_id']}")
        typer.echo(f"PDF dir        : {settings.pdf_dir}")
        typer.echo(f"Indexed        : {'Có' if stats['exists'] else 'Chưa'}")
        typer.echo(f"Files / Pages / Chunks: {stats['file_count']} / {stats['page_count']} / {stats['chunk_count']}")
        typer.echo(f"BM25 ready     : {'Có' if stats['bm25_ready'] else 'Chưa'}")
    except Exception as exc:
        _print_friendly_error(exc)
        raise typer.Exit(code=1)


@app.command()
def ingest(
    reset: bool = typer.Option(False, "--reset", help="Xóa collection cũ và index lại từ đầu."),
    mode: Optional[Literal["api", "local"]] = typer.Option(
        None, "--mode", "-m", help="Ghi đè MODE (api | local)."
    ),
    provider: Optional[Literal["openai", "anthropic", "google"]] = typer.Option(
        None, "--provider", "-p", help="Ghi đè API_PROVIDER (google=Gemini Free | openai | anthropic)."
    ),
    pdf_dir: Optional[Path] = typer.Option(
        None, "--pdf-dir", help="Thư mục chứa PDF (mặc định đọc từ .env)."
    ),
) -> None:
    """Nạp và index toàn bộ file PDF trong thư mục cấu hình."""
    try:
        settings = _load_settings(mode=mode, provider=provider, pdf_dir=pdf_dir)
        typer.echo(
            f"Bắt đầu ingest | mode={settings.mode} | embedding={settings.active_embedding_model} "
            f"| pdf_dir={settings.pdf_dir}"
        )

        def _on_progress(idx: int, total: int, rel_path: str) -> None:
            typer.echo(f"  [{idx}/{total}] {rel_path}")

        stats = ingest_pdfs(
            settings,
            reset=reset,
            progress_callback=_on_progress,
        )
        typer.secho("\nHoàn tất ingestion!", fg=typer.colors.GREEN)
        typer.echo(f"  Collection    : {stats.collection_id}")
        typer.echo(f"  Tổng file PDF : {stats.total_files}")
        typer.echo(f"  Đã index mới  : {stats.indexed_files}")
        typer.echo(f"  Bỏ qua (cũ)   : {stats.skipped_files}")
        typer.echo(f"  Đã gỡ bỏ      : {stats.removed_files}")
        typer.echo(f"  Lỗi (bỏ qua)  : {len(stats.failed_files)}")
        typer.echo(f"  Tổng trang    : {stats.total_pages} (nghi scan: {stats.scanned_pages})")
        typer.echo(f"  Tổng chunks   : {stats.total_chunks}")
        typer.echo(f"  Thời gian     : {stats.elapsed_seconds:.2f}s")
        if stats.failed_files:
            typer.secho("  File lỗi: " + ", ".join(stats.failed_files), fg=typer.colors.YELLOW)
    except (ValueError, ProviderError, VectorStoreNotReadyError) as exc:
        _print_friendly_error(exc)
        raise typer.Exit(code=1)
    except Exception as exc:
        _print_friendly_error(exc)
        raise typer.Exit(code=1)


@app.command()
def ask(
    question: str = typer.Argument(..., help="Câu hỏi cần tra cứu trong tài liệu PDF."),
    mode: Optional[Literal["api", "local"]] = typer.Option(
        None, "--mode", "-m", help="Ghi đè MODE (api | local)."
    ),
    provider: Optional[Literal["openai", "anthropic", "google"]] = typer.Option(
        None, "--provider", "-p", help="Ghi đè API_PROVIDER (google=Gemini Free | openai | anthropic)."
    ),
    retrieval: Optional[Literal["hybrid", "semantic", "keyword"]] = typer.Option(
        None, "--retrieval", "-r", help="Kiểu truy xuất: hybrid | semantic | keyword."
    ),
    source: Optional[str] = typer.Option(
        None, "--source", "-s", help="Lọc theo tên file, rel_path hoặc chủ đề."
    ),
    no_stream: bool = typer.Option(False, "--no-stream", help="Tắt streaming."),
) -> None:
    """Hỏi một câu đơn lẻ và in câu trả lời kèm nguồn trích dẫn."""
    try:
        settings = _load_settings(mode=mode, provider=provider, retrieval=retrieval)
        bot = RAGChatbot(
            settings,
            retrieval_mode=retrieval,
            source_filter=source,
            check_local=(settings.mode == "local"),
        )

        if no_stream:
            resp = bot.ask(question, session_id="cli_single")
            typer.echo(resp.answer)
            citations_str = format_citations_text(resp.citations)
            if citations_str:
                typer.echo("\n" + citations_str)
            return

        final_resp = None
        for event in bot.stream(question, session_id="cli_single"):
            if event.type == "token":
                sys.stdout.write(event.token)
                sys.stdout.flush()
            elif event.type == "done":
                final_resp = event.response
        typer.echo("")
        if final_resp:
            citations_str = format_citations_text(final_resp.citations)
            if citations_str:
                typer.echo("\n" + citations_str)
    except (ValueError, ProviderError, VectorStoreNotReadyError) as exc:
        _print_friendly_error(exc)
        raise typer.Exit(code=1)
    except Exception as exc:
        _print_friendly_error(exc)
        raise typer.Exit(code=1)


@app.command()
def chat(
    mode: Optional[Literal["api", "local"]] = typer.Option(
        None, "--mode", "-m", help="Ghi đè MODE (api | local)."
    ),
    provider: Optional[Literal["openai", "anthropic", "google"]] = typer.Option(
        None, "--provider", "-p", help="Ghi đè API_PROVIDER (google=Gemini Free | openai | anthropic)."
    ),
    retrieval: Optional[Literal["hybrid", "semantic", "keyword"]] = typer.Option(
        None, "--retrieval", "-r", help="Kiểu truy xuất: hybrid | semantic | keyword."
    ),
    source: Optional[str] = typer.Option(
        None, "--source", "-s", help="Lọc theo tên file, rel_path hoặc chủ đề."
    ),
    session: str = typer.Option("cli_default", "--session", help="Session ID cho bộ nhớ hội thoại."),
) -> None:
    """Mở vòng lặp hội thoại tương tác (nhớ 5 lượt gần nhất)."""
    try:
        settings = _load_settings(mode=mode, provider=provider, retrieval=retrieval)
        bot = RAGChatbot(
            settings,
            retrieval_mode=retrieval,
            source_filter=source,
            check_local=(settings.mode == "local"),
        )
        summary = provider_summary(settings)
        typer.secho(
            f"RAG Chat [{summary['mode']}/{summary['llm_model']} | {settings.retrieval_mode}]",
            fg=typer.colors.CYAN,
            bold=True,
        )
        typer.echo("Lệnh hỗ trợ: /clear (xóa lịch sử), /status, /exit\n")

        while True:
            try:
                user_input = input(f"[Nhớ {bot.turn_count(session)}/{settings.max_history_turns}] Bạn: ").strip()
            except (EOFError, KeyboardInterrupt):
                typer.echo("\nTạm biệt!")
                break

            if not user_input:
                continue
            if user_input.lower() in {"/exit", "/quit", "exit", "quit"}:
                typer.echo("Tạm biệt!")
                break
            if user_input.lower() == "/clear":
                bot.clear_history(session)
                typer.secho("Đã xóa lịch sử hội thoại.", fg=typer.colors.YELLOW)
                continue
            if user_input.lower() == "/status":
                typer.echo(
                    f"Session={session} | Đang nhớ {bot.turn_count(session)}/{settings.max_history_turns} lượt"
                )
                continue

            typer.secho("Bot: ", fg=typer.colors.GREEN, nl=False)
            final_resp = None
            try:
                for event in bot.stream(user_input, session_id=session):
                    if event.type == "token":
                        sys.stdout.write(event.token)
                        sys.stdout.flush()
                    elif event.type == "done":
                        final_resp = event.response
                typer.echo("")
                if final_resp:
                    citations_str = format_citations_text(final_resp.citations)
                    if citations_str:
                        typer.echo(citations_str)
                typer.echo("")
            except Exception as exc:
                typer.echo("")
                _print_friendly_error(exc)
    except (ValueError, ProviderError, VectorStoreNotReadyError) as exc:
        _print_friendly_error(exc)
        raise typer.Exit(code=1)
    except Exception as exc:
        _print_friendly_error(exc)
        raise typer.Exit(code=1)


if __name__ == "__main__":
    app()
