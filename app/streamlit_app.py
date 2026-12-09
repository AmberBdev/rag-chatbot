"""Streamlit web UI for the RAG PDF Chatbot."""

from __future__ import annotations

from pathlib import Path
from typing import Iterator

import streamlit as st

from rag.chain import RAGChatbot, RAGResponse
from rag.config import PROVIDER_DEFAULT_MODELS, Settings
from rag.conversations import Conversation, ConversationStore
from rag.ingestion import ingest_pdfs
from rag.memory import MemoryStore
from rag.providers import ProviderError, embedding_id, get_embeddings, get_llm
from rag.retriever import HybridRetriever, build_retriever
from rag.utils import setup_logging
from rag.vectorstore import VectorStoreNotReadyError, get_store_stats

st.set_page_config(
    page_title="RAG PDF Chatbot",
    page_icon="📚",
    layout="wide",
)


def _init_session_state(base: Settings) -> tuple[ConversationStore, MemoryStore, Conversation]:
    if "conversation_store" not in st.session_state:
        st.session_state.conversation_store = ConversationStore(base.conversations_file)
    if "memory_store" not in st.session_state:
        st.session_state.memory_store = MemoryStore(
            max_turns=base.max_history_turns,
            max_tokens=base.max_history_tokens,
        )

    conv_store: ConversationStore = st.session_state.conversation_store
    memory_store: MemoryStore = st.session_state.memory_store

    conversations = conv_store.list_conversations()
    if not conversations:
        active_conv = conv_store.create()
        st.session_state.session_id = active_conv.id
    else:
        current_id = st.session_state.get("session_id")
        active_conv = conv_store.get(current_id) if current_id else None
        if active_conv is None:
            active_conv = conversations[0]
            st.session_state.session_id = active_conv.id

    conv_store.sync_memory(active_conv.id, memory_store)
    return conv_store, memory_store, active_conv


def _is_valid_pdf_bytes(data: bytes) -> bool:
    return data.startswith(b"%PDF-")


@st.cache_resource(show_spinner=False)
def _get_cached_components(
    *,
    mode: str,
    api_provider: str,
    api_llm_model: str,
    api_embedding_model: str,
    api_key_override: str | None,
    local_backend: str,
    local_llm_model: str,
    local_embedding_model: str,
    retrieval_mode: str,
    top_k: int,
    source_filter: str | None,
    vectorstore_dir: str,
) -> tuple[object, HybridRetriever]:
    """Cache LLM, embeddings, Chroma vectorstore, and BM25 index across Streamlit reruns."""
    key_kwargs: dict[str, object] = {}
    if api_key_override:
        key_field = {
            "openai": "openai_api_key",
            "anthropic": "anthropic_api_key",
            "google": "google_api_key",
        }.get(api_provider)
        if key_field:
            key_kwargs[key_field] = api_key_override

    settings = Settings(
        mode=mode,
        api_provider=api_provider,
        api_llm_model=api_llm_model,
        api_embedding_model=api_embedding_model,
        local_backend=local_backend,
        local_llm_model=local_llm_model,
        local_embedding_model=local_embedding_model,
        retrieval_mode=retrieval_mode,
        top_k=top_k,
        vectorstore_dir=Path(vectorstore_dir),
        **key_kwargs,
    )
    check_local = settings.mode == "local"
    llm = get_llm(settings, check_local=check_local)
    embeddings = get_embeddings(settings, check_local=check_local)
    retriever = build_retriever(
        settings,
        embeddings=embeddings,
        retrieval_mode=retrieval_mode,  # type: ignore[arg-type]
        top_k=top_k,
        source_filter=source_filter,
    )
    return llm, retriever


def main() -> None:
    base_settings = Settings()
    setup_logging(base_settings.log_level)
    conv_store, memory_store, active_conv = _init_session_state(base_settings)

    st.title("📚 Chatbot RAG trả lời từ tài liệu PDF")
    st.caption(f"💬 **{active_conv.title}**")

    with st.sidebar:
        st.header("💬 Cuộc trò chuyện")
        if st.button("➕ Cuộc trò chuyện mới", type="primary", use_container_width=True):
            new_conv = conv_store.create()
            st.session_state.session_id = new_conv.id
            st.rerun()

        conversations = conv_store.list_conversations()
        list_container = st.container(height=220) if len(conversations) > 4 else st.container()
        with list_container:
            for conv in conversations:
                is_active = conv.id == active_conv.id
                c_select, c_del = st.columns([5, 1])
                label = f"▶ {conv.title}" if is_active else conv.title
                if c_select.button(
                    label,
                    key=f"select_conv_{conv.id}",
                    type="primary" if is_active else "secondary",
                    use_container_width=True,
                ):
                    if not is_active:
                        st.session_state.session_id = conv.id
                        conv_store.sync_memory(conv.id, memory_store)
                        st.rerun()
                if c_del.button(
                    "🗑️",
                    key=f"del_conv_{conv.id}",
                    help="Xóa cuộc trò chuyện này",
                    use_container_width=True,
                ):
                    conv_store.delete(conv.id)
                    memory_store.clear(conv.id)
                    if is_active:
                        remaining = conv_store.list_conversations()
                        if remaining:
                            st.session_state.session_id = remaining[0].id
                            conv_store.sync_memory(remaining[0].id, memory_store)
                        else:
                            fresh = conv_store.create()
                            st.session_state.session_id = fresh.id
                    st.rerun()

        with st.expander("✏️ Đổi tên cuộc trò chuyện"):
            new_title = st.text_input(
                "Tên mới",
                value=active_conv.title,
                key=f"rename_input_{active_conv.id}",
                label_visibility="collapsed",
            )
            if st.button("Lưu tên", key=f"rename_btn_{active_conv.id}", use_container_width=True):
                if new_title.strip():
                    conv_store.rename(active_conv.id, new_title)
                    st.rerun()

        turns = memory_store.turn_count(active_conv.id)
        st.caption(f"🧠 Bộ nhớ hội thoại: **đang nhớ {turns}/{base_settings.max_history_turns} lượt**")
        if st.button("🧹 Xóa tin nhắn hội thoại này", use_container_width=True):
            memory_store.clear(active_conv.id)
            conv_store.clear_messages(active_conv.id)
            st.rerun()

        st.divider()
        st.header("⚙️ Cấu hình")
        mode = st.radio(
            "Chế độ hoạt động",
            options=["api", "local"],
            index=0 if base_settings.mode == "api" else 1,
            horizontal=True,
        )

        overrides: dict[str, object] = {"mode": mode}
        api_key_override: str | None = None

        if mode == "api":
            provider_options = ["google", "openai", "anthropic"]
            provider_labels = {
                "google": "google (Gemini API miễn phí)",
                "openai": "openai",
                "anthropic": "anthropic",
            }
            api_provider = st.selectbox(
                "API Provider",
                options=provider_options,
                index=provider_options.index(base_settings.api_provider),
                format_func=lambda p: provider_labels[p],
            )
            default_llm, default_emb = PROVIDER_DEFAULT_MODELS[api_provider]
            if api_provider == base_settings.api_provider:
                default_llm = base_settings.api_llm_model
                default_emb = base_settings.api_embedding_model

            if api_provider == "google":
                st.caption(
                    "🔑 Lấy Gemini API key miễn phí tại "
                    "[Google AI Studio](https://aistudio.google.com/apikey)"
                )

            existing_key = base_settings.get_secret(api_provider)
            key_placeholder = "Đã cấu hình trong .env (để trống để dùng)" if existing_key else "Dán API key vào đây..."
            entered_key = st.text_input(
                f"{api_provider.upper()} API Key",
                value="",
                type="password",
                placeholder=key_placeholder,
                key=f"api_key_input_{api_provider}",
            ).strip()
            if entered_key:
                api_key_override = entered_key
                overrides[f"{api_provider}_api_key"] = entered_key

            llm_model = st.text_input(
                "LLM Model", value=default_llm, key=f"llm_model_{api_provider}"
            )
            emb_model = st.text_input(
                "Embedding Model", value=default_emb, key=f"emb_model_{api_provider}"
            )
            overrides.update(
                {
                    "api_provider": api_provider,
                    "api_llm_model": llm_model,
                    "api_embedding_model": emb_model,
                }
            )
        else:
            local_backend = st.selectbox(
                "Local Backend",
                options=["ollama", "huggingface"],
                index=["ollama", "huggingface"].index(base_settings.local_backend),
            )
            llm_model = st.text_input("Local LLM Model", value=base_settings.local_llm_model)
            emb_model = st.text_input("Local Embedding Model", value=base_settings.local_embedding_model)
            overrides.update(
                {
                    "local_backend": local_backend,
                    "local_llm_model": llm_model,
                    "local_embedding_model": emb_model,
                }
            )

        retrieval_mode = st.selectbox(
            "Kiểu truy xuất",
            options=["hybrid", "semantic", "keyword"],
            index=["hybrid", "semantic", "keyword"].index(base_settings.retrieval_mode),
        )
        top_k = st.slider("Top K chunks", min_value=1, max_value=15, value=base_settings.top_k)
        overrides.update({"retrieval_mode": retrieval_mode, "top_k": top_k})

        active_settings = Settings(**overrides)
        stats = get_store_stats(active_settings)

        # Optional filter by topic or file
        file_options = ["(Tất cả tài liệu)"] + stats["files"]
        selected_filter = st.selectbox("Lọc theo tài liệu", options=file_options)
        source_filter = None if selected_filter == "(Tất cả tài liệu)" else selected_filter

        st.divider()
        st.subheader("📊 Trạng thái")
        st.caption(f"Collection: `{embedding_id(active_settings)}`")
        st.caption(
            f"Đã index: **{stats['file_count']}** file · **{stats['page_count']}** trang · **{stats['chunk_count']}** chunks"
        )

        if not stats["exists"]:
            st.warning("Collection của mode này chưa được index. Hãy nhấn nút **Index tài liệu** bên dưới.")

        st.divider()
        st.subheader("📄 Quản lý PDF")
        uploaded_files = st.file_uploader(
            f"Upload PDF (tối đa {active_settings.max_upload_mb}MB/file)",
            type=["pdf"],
            accept_multiple_files=True,
        )
        if uploaded_files:
            if "saved_uploads" not in st.session_state:
                st.session_state.saved_uploads = set()
            upload_dir = Path(active_settings.pdf_dir) / "uploaded"
            upload_dir.mkdir(parents=True, exist_ok=True)
            saved = 0
            max_bytes = active_settings.max_upload_mb * 1024 * 1024
            for uf in uploaded_files:
                file_sig = (uf.name, uf.size)
                if file_sig in st.session_state.saved_uploads:
                    continue
                raw = uf.getvalue()
                if len(raw) > max_bytes:
                    st.error(f"File `{uf.name}` vượt quá giới hạn {active_settings.max_upload_mb}MB.")
                    continue
                if not _is_valid_pdf_bytes(raw):
                    st.error(f"File `{uf.name}` không đúng định dạng PDF hợp lệ.")
                    continue
                safe_name = Path(uf.name).name
                (upload_dir / safe_name).write_bytes(raw)
                st.session_state.saved_uploads.add(file_sig)
                saved += 1
            if saved:
                st.success(f"Đã lưu {saved} file vào `{upload_dir}`. Nhấn **Index tài liệu** để cập nhật.")

        col1, col2 = st.columns(2)
        do_index = col1.button("Index tài liệu", use_container_width=True)
        do_reset = col2.button("Reset & Index", use_container_width=True)

        if do_index or do_reset:
            progress_bar = st.progress(0.0, text="Đang chuẩn bị index...")
            try:
                def _cb(idx: int, total: int, rel_path: str) -> None:
                    progress_bar.progress(idx / max(1, total), text=f"[{idx}/{total}] {rel_path}")

                ingest_stats = ingest_pdfs(
                    active_settings,
                    reset=do_reset,
                    progress_callback=_cb,
                )
                _get_cached_components.clear()
                progress_bar.empty()
                st.success(
                    f"Xong! Mới: {ingest_stats.indexed_files}, Bỏ qua: {ingest_stats.skipped_files}, "
                    f"Chunks: {ingest_stats.total_chunks} ({ingest_stats.elapsed_seconds:.1f}s)"
                )
                if ingest_stats.failed_files:
                    st.warning(f"Bỏ qua {len(ingest_stats.failed_files)} file lỗi.")
                st.rerun()
            except Exception as exc:
                progress_bar.empty()
                st.error(f"Lỗi khi index: {exc}")

    # Render chat history for the active conversation
    for msg in active_conv.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            citations = msg.get("citations") or []
            if citations:
                with st.expander(f"Nguồn trích dẫn ({len(citations)})"):
                    for c in citations:
                        st.markdown(f"- **`[{c['source']} – trang {c['page']}]`** — _{c['snippet']}_")

    # Handle new user prompt
    prompt = st.chat_input("Nhập câu hỏi về tài liệu PDF...")
    if prompt:
        with st.chat_message("user"):
            st.markdown(prompt)

        with st.chat_message("assistant"):
            try:
                llm, retriever = _get_cached_components(
                    mode=active_settings.mode,
                    api_provider=active_settings.api_provider,
                    api_llm_model=active_settings.api_llm_model,
                    api_embedding_model=active_settings.api_embedding_model,
                    api_key_override=api_key_override,
                    local_backend=active_settings.local_backend,
                    local_llm_model=active_settings.local_llm_model,
                    local_embedding_model=active_settings.local_embedding_model,
                    retrieval_mode=retrieval_mode,
                    top_k=top_k,
                    source_filter=source_filter,
                    vectorstore_dir=str(active_settings.vectorstore_dir),
                )
                bot = RAGChatbot(
                    active_settings,
                    llm=llm,  # type: ignore[arg-type]
                    retriever=retriever,
                    memory_store=memory_store,
                )

                final_holder: dict[str, RAGResponse | None] = {"response": None}

                def _token_generator() -> Iterator[str]:
                    for event in bot.stream(prompt, session_id=active_conv.id):
                        if event.type == "token":
                            yield event.token
                        elif event.type == "done":
                            final_holder["response"] = event.response

                full_answer = st.write_stream(_token_generator())
                resp = final_holder["response"]
                serialized_citations = []
                if resp and resp.citations:
                    serialized_citations = [
                        {"source": c.source, "page": c.page, "snippet": c.snippet}
                        for c in resp.citations
                    ]
                    with st.expander(f"Nguồn trích dẫn ({len(serialized_citations)})"):
                        for c in serialized_citations:
                            st.markdown(f"- **`[{c['source']} – trang {c['page']}]`** — _{c['snippet']}_")

                conv_store.append_message(active_conv.id, "user", prompt)
                conv_store.append_message(
                    active_conv.id,
                    "assistant",
                    str(full_answer),
                    citations=serialized_citations,
                )
                st.rerun()
            except (ValueError, ProviderError, VectorStoreNotReadyError) as exc:
                st.error(str(exc))
            except Exception as exc:
                st.error(f"Đã xảy ra lỗi khi xử lý câu hỏi: {exc}")


if __name__ == "__main__":
    main()
