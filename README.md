# 📚 RAG PDF Chatbot (LangChain)

![Python](https://img.shields.io/badge/Python-3.11%2B-blue?logo=python&logoColor=white)
![LangChain](https://img.shields.io/badge/LangChain-1.x-1C3C3C?logo=langchain&logoColor=white)
![Qdrant](https://img.shields.io/badge/Vector%20DB-Qdrant%20Local-DC244C?logo=qdrant&logoColor=white)
![FastAPI](https://img.shields.io/badge/API-FastAPI-009688?logo=fastapi&logoColor=white)
![Tests](https://img.shields.io/badge/Tests-pytest%20%7C%20ruff-brightgreen)

Hệ thống chatbot hỏi–đáp dựa trên nội dung tài liệu PDF theo kiến trúc **RAG (Retrieval-Augmented Generation)** xây dựng bằng **LangChain**, sử dụng **OpenRouter** làm provider duy nhất cho cả LLM và embedding (API tương thích OpenAI, đổi model chỉ bằng slug trong `.env`), tích hợp **Hybrid Retrieval (Semantic + BM25 tiếng Việt)**, **bộ nhớ hội thoại cửa sổ trượt 5 lượt**, **quản lý đa hội thoại**, **streaming** và **trích dẫn nguồn chính xác đến từng trang**.

---

## ✨ Tính năng nổi bật

- **Một API key, mọi model qua OpenRouter**: Chỉ cần `OPENROUTER_API_KEY`; chat và embedding đều gọi qua endpoint OpenAI-compatible của OpenRouter (`https://openrouter.ai/api/v1`), đổi model bằng slug (`anthropic/claude-haiku-5.5`, `openai/gpt-5-nano`, `deepseek/deepseek-v4-flash`, ...) mà không sửa code. Mặc định đã chọn theo giá live trên OpenRouter (2026-12-12): LLM `anthropic/claude-haiku-5.5` ($0.10/$0.50 mỗi 1M token) và embedding `openai/text-embedding-3-small` (1536 chiều nguyên bản; chọn vì throughput qua OpenRouter nhanh hơn hẳn qwen3-embedding-8b trong đo thực tế) — xem mục *Cấu hình OpenRouter*.
- **Cô lập Vector Store theo Embedding Model**: Mỗi embedding model lưu tại một collection riêng trên **Qdrant local** (`<collection_id>`, server Docker tại `http://localhost:6333` — dashboard tại `/dashboard`), tránh xung đột vector khi đổi model. Chỉ manifest ingestion (SHA-256) và cache BM25 nằm ở thư mục local `data/state/`.
- **Ingestion tăng dần (Incremental)**: Quét đệ quy thư mục tài liệu — PDF bằng PyMuPDF và Markdown (sinh bởi OCR service, giữ số trang từ heading `## Trang <n>` để trích dẫn chính xác) — tự động loại header/footer lặp, chuẩn hóa Unicode NFC, **chunking ngữ nghĩa mặc định** (`CHUNKING_STRATEGY=semantic`: ngắt tại các ranh giới câu có độ tương đồng thấp nhất theo embedding, `CHUNK_SIZE` là trần cứng; đặt `recursive` để cắt cố định theo ký tự), dùng manifest SHA-256 để chỉ index file mới/thay đổi và xóa vector của file bị gỡ.
- **Hybrid Retrieval (RRF + Relevance Gate)**: Kết hợp Qdrant MMR/Similarity + `BM25Plus` (tối ưu recall tiếng Việt có dấu/không dấu) qua Weighted Reciprocal Rank Fusion, có cổng lọc độ liên quan (`MIN_RELEVANCE_SCORE`), lọc theo file/chủ đề và tùy chọn Cross-Encoder Rerank (`BAAI/bge-reranker-v2-m3`).
- **Bộ nhớ hội thoại 5 lượt & Query Rewriting**: Cửa sổ trượt giữ tối đa 5 lượt hỏi–đáp gần nhất (tự cắt thêm theo ngân sách token), tự động viết lại câu hỏi nối tiếp thành truy vấn độc lập trước khi tìm kiếm.
- **Bám sát tài liệu & Trích dẫn nguồn**: Từ chối rõ ràng khi tài liệu không có thông tin; luôn trả kèm `[tên_file – trang X]` và đoạn trích ngắn. Phòng chống Prompt Injection cơ bản và tự động che API key trong log.
- **Đầy đủ CLI, API & Web UI**: Backend **FastAPI** (`backend/`) phục vụ REST + SSE streaming và giao diện web tĩnh (`frontend/`), CLI dòng lệnh (`Typer`) dùng chung core; hỗ trợ upload PDF, index tài liệu và lưu trữ bền vững nhiều cuộc trò chuyện (`data/conversations.json`).

---

## 🏗️ Kiến trúc tổng quan

```text
                ┌──────────────── INGESTION (offline) ────────────────┐
 PDF files ──►  PyMuPDF ──► Clean (NFC) ──► Split ──► Embeddings ──► Qdrant + BM25
                                                          ▲          (+ manifest.json)
                                         (qua OpenRouter theo .env)

                ┌──────────────── QUERY (online) ─────────────────────┐
 Câu hỏi ──► (Rewrite theo 5 lượt chat) ──► Hybrid Retriever (RRF) ──► Prompt + <context>
                                            (Qdrant MMR + Gate + BM25)         │
                                                                               ▼
                                                                    LLM (OpenRouter)
                                                                               │
                                                                               ▼
                                                              Câu trả lời + Nguồn [file – trang]
```

---

## 📁 Cấu trúc thư mục

```text
.
├── backend/                   # FastAPI backend + CLI (Typer)
│   ├── main.py                # create_app(): gắn routers + phục vụ frontend/ tại /
│   ├── state.py               # AppState: ConversationStore, MemoryStore, cache bot theo cấu hình
│   ├── schemas.py             # Request/response models (chat, conversations, status, ingest)
│   ├── sse.py                 # Định dạng Server-Sent Events
│   ├── deps.py                # Dependency lấy AppState từ app.state
│   ├── cli.py                 # CLI (Typer): status, ingest, ask, chat
│   └── routers/               # meta (health/config/status), conversations (CRUD), chat (SSE), documents (upload/ingest)
├── frontend/                  # Giao diện web tĩnh (HTML/CSS/JS thuần, không cần build)
│   ├── index.html
│   ├── styles.css
│   └── app.js                 # Gọi API + đọc SSE streaming, quản lý hội thoại/PDF/cấu hình
├── src/rag/
│   ├── config.py              # Settings tập trung (pydantic-settings)
│   ├── providers.py           # Factory get_llm() / get_embeddings() qua OpenRouter
│   ├── chunking.py            # Semantic chunking theo độ tương đồng giữa các câu liên tiếp
│   ├── ingestion.py           # Load PDF -> Clean -> Split (semantic/recursive) -> Batch Embed -> BM25 sync
│   ├── qdrant_store.py        # Quản lý Qdrant local collection (Docker server / embedded) & SHA-256 manifest
│   ├── retriever.py           # HybridRetriever (Qdrant MMR + BM25Plus + RRF + Gate + Rerank)
│   ├── memory.py              # SlidingWindowChatHistory (5 lượt / 2000 tokens)
│   ├── prompts.py             # Prompt rewrite (few-shot) & QA grounded prompt
│   ├── chain.py               # LCEL RAGChatbot (ask & stream)
│   ├── citations.py           # Khử trùng lặp nguồn & định dạng trích dẫn
│   ├── conversations.py       # Lưu trữ đa hội thoại bền vững (JSON atomic write)
│   └── utils.py               # Logging + secret redaction, SHA-256, NFC, strip_accents
├── eval/
│   ├── questions.jsonl        # Bộ 22 câu hỏi đánh giá (in-scope & out-of-scope)
│   ├── run_eval.py            # Script benchmark Hit@K, Correctness, Refusal, Latency
│   └── report.md              # Báo cáo kết quả đánh giá
├── tests/                     # 29 unit/integration/API tests (chạy hoàn toàn offline, fake bot)
├── docker-compose.yml         # Qdrant local (docker compose up -d) — persist data/qdrant_storage/
├── .env.example               # Mẫu cấu hình môi trường
├── pyproject.toml             # Khai báo dependencies (project + dev + optional)
└── uv.lock                    # Lockfile do uv sinh ra
```

---

## 🚀 Cài đặt nhanh

Yêu cầu: **Python 3.11+**, [**uv**](https://docs.astral.sh/uv/getting-started/installation/) và **Docker + Docker Compose** (để chạy Qdrant local). Dependencies được khai báo trong `pyproject.toml` và khóa phiên bản trong `uv.lock`; `uv` tự tạo môi trường ảo `.venv` — không cần `pip`/`venv` thủ công.

```bash
# 1. Clone repository
git clone <url-repo-cua-ban>
cd rag-chatbot

# 2. Cài đặt uv (Linux/macOS) — bỏ qua nếu đã có
curl -LsSf https://astral.sh/uv/install.sh | sh

# 3. Tạo môi trường ảo .venv và cài đặt dependencies (gồm dev: pytest, ruff)
uv sync

# 4. Tạo file cấu hình từ mẫu
cp .env.example .env

# 5. Chạy Qdrant local (mặc định QDRANT_URL=http://localhost:6333 trong .env)
docker compose up -d
curl http://localhost:6333/healthz   # {"status":"ok"} — dashboard: http://localhost:6333/dashboard
```

> Dữ liệu vector persist tại `./data/qdrant_storage/` (đã đưa vào `.gitignore`); `docker compose down` chỉ dừng server, không xoá dữ liệu. Không dùng Docker? Chạy server Qdrant bằng binary/container khác lắng nghe ở `localhost:6333`, hoặc đặt `QDRANT_PATH=data/qdrant` trong `.env` để dùng Qdrant embedded không cần server (chủ yếu cho tests/dev offline — giá trị này được ưu tiên hơn `QDRANT_URL`).

Từ đây dùng `uv run ...` để chạy trong môi trường ảo (không cần activate):

*(Tùy chọn)* Nếu muốn bật Cross-Encoder Rerank (`USE_RERANK=true`, chạy cục bộ):
```bash
uv sync --extra rerank
```

---

## ⚙️ Cấu hình OpenRouter

Toàn bộ LLM và embedding đều đi qua [OpenRouter](https://openrouter.ai/docs/quickstart) — endpoint tương thích OpenAI (`https://openrouter.ai/api/v1`), nên project dùng `langchain-openai` trỏ vào OpenRouter mà không cần SDK riêng. Đổi model = đổi slug, không sửa code.

1. Tạo API key tại openrouter.ai (Settings > Keys), key có dạng `sk-or-v1-...`.
2. Điền vào `.env` (xem `.env.example`):
   ```env
   OPENROUTER_API_KEY=sk-or-v1-...
   OPENROUTER_BASE_URL=https://openrouter.ai/api/v1
   OPENROUTER_LLM_MODEL=anthropic/claude-haiku-5.5
   OPENROUTER_EMBEDDING_MODEL=openai/text-embedding-3-small
   EMBEDDING_DIMENSIONS=1536
   QDRANT_URL=http://localhost:6333   # Qdrant local: docker compose up -d (QDRANT_PATH để trống)
   PDF_DIR=data/pdfs
   ```
   Lý do chọn mặc định (đối chiếu trực tiếp với API catalog của OpenRouter ngày 2026-12-12; embedding rẻ tiền gần như không quyết định chi phí vì toàn bộ `data/` chỉ tốn vài chục xu một lần, nên ưu tiên chất lượng retrieval tiếng Việt/đa ngôn ngữ):

   | Vai trò | Mặc định | Giá /1M token | Vì sao |
   |---|---|---|---|
   | LLM | `anthropic/claude-haiku-5.5` | $0.10 vào / $0.50 ra | Intelligence/healthcare-index cao nhất nhóm rẻ; bám ngữ cảnh và từ chối đúng khi tài liệu không có đáp án (quan trọng với nội dung y tế); ~4× rẻ hơn/query so với `google/gemini-3.5-flash-lite` cũ ($0.30/$2.50). Rẻ nhất đáng tin cậy: `openai/gpt-5-nano` ($0.05/$0.40); rẻ output nhất: `deepseek/deepseek-v4-flash` ($0.09/$0.18) |
   | Embedding | `openai/text-embedding-3-small` | $0.02/1M token | Chọn theo **throughput đo thực tế** trên corpus này qua OpenRouter (2026-12-12): ~164 câu/s (8 luồng x batch 64) so với `qwen/qwen3-embedding-8b` chỉ ~8 câu/s (provider thắt ~300 token/s dù song song) và `baai/bge-m3` ~29 câu/s. 1536 chiều nguyên bản, không cắt Matryoshka. Bản `:batch` của model này chỉ dùng qua Batch API bất đồng bộ (404 ở embeddings endpoint đồng bộ) nên không dùng. Đổi lại khi cần chất lượng tối đa: `baai/bge-m3` (1024 chiều, $0.01/1M) hoặc `qwen/qwen3-embedding-8b` + `EMBEDDING_DIMENSIONS=1024` |
   | Rerank (tùy chọn, local) | `BAAI/bge-reranker-v2-m3` | Miễn phí (cài `--extra rerank`) | Mặc định tắt; chỉ bật `USE_RERANK=true` sau khi bộ eval y tế trong `eval/questions.jsonl` chứng minh Hit@K tăng |

   Một số slug khác: LLM — `openai/gpt-4o-mini`, `openrouter/free` (model miễn phí trên OpenRouter, rate-limit thay đổi theo thời gian); Embedding — `baai/bge-m3`, `openai/text-embedding-3-small`, `nvidia/nemotron-3.5-embed-8b:free`. Danh sách đầy đủ: https://openrouter.ai/models (embedding: `GET /api/v1/embeddings/models`).
3. Khởi động Qdrant local, đặt PDF vào thư mục cấu hình bởi `PDF_DIR` trong `.env` (hỗ trợ quét đệ quy thư mục con), rồi index và chạy:
   ```bash
   docker compose up -d
   uv run python -m backend.cli ingest
   uv run python -m backend.cli chat
   ```

> **Lưu ý**: Qdrant chạy **local** bằng Docker Compose (`docker compose up -d`, mặc định `QDRANT_URL=http://localhost:6333`, không cần API key). Đổi `OPENROUTER_EMBEDDING_MODEL` sẽ tạo collection mới trên Qdrant local — chạy lại `ingest` cho collection đó. Nếu đặt `QDRANT_PATH=data/qdrant` trong `.env`, app dùng Qdrant embedded (không cần server; chủ yếu cho tests/dev offline) và giá trị này được ưu tiên hơn `QDRANT_URL`. Dữ liệu embedded cũ trong `data/qdrant/` không tự chuyển sang server Docker — lần đầu chuyển sang server local hãy chạy `uv run python -m backend.cli ingest --reset` để index lại từ đầu. Chi phí/rate-limit tính theo model đã chọn trên OpenRouter; xem thêm `OPENROUTER_APP_TITLE` / `OPENROUTER_HTTP_REFERER` (header attribution tuỳ chọn) trong `.env.example`.

---

## 💻 Hướng dẫn sử dụng

### 1. Giao diện Web (FastAPI backend + frontend tĩnh)
Chạy backend (mặc định `API_HOST`/`API_PORT` trong `.env`, mặc định `127.0.0.1:8000`):
```bash
uv run rag-serve
# hoặc: uv run uvicorn backend.main:app --reload --port 8000
```
Mở **http://127.0.0.1:8000** — backend phục vụ luôn thư mục `frontend/` tại `/` và API tại `/api/...` (xem `/docs` để thử API bằng Swagger UI). Frontend là HTML/CSS/JS thuần trong `frontend/`, không cần Node/build step; nếu muốn phục vụ frontend bằng static server riêng ở cổng khác, mở kèm query `?api=http://127.0.0.1:8000` để frontend gọi đúng backend.

Các thao tác trực tiếp trên giao diện:
- **Quản lý hội thoại**: Tạo mới, chuyển đổi, đổi tên, xóa cuộc trò chuyện; theo dõi bộ đếm `đang nhớ x/5 lượt`.
- **Cấu hình OpenRouter**: Dán `OPENROUTER_API_KEY` tạm thời (giữ trong bộ nhớ trang, không lưu xuống đĩa), đổi slug LLM/Embedding model, chọn kiểu truy xuất (`hybrid` / `semantic` / `keyword`), chỉnh `Top K` và lọc theo tài liệu.
- **Quản lý PDF**: Upload trực tiếp nhiều file PDF (tối đa `50 MB/file`), bấm **Index tài liệu** hoặc **Reset & Index** với thanh tiến độ trực tiếp từ SSE.

### 2. Giao diện dòng lệnh (CLI)
```bash
# Kiểm tra cấu hình & trạng thái collection hiện tại
uv run python -m backend.cli status

# Index PDF (chỉ xử lý file mới/đổi; thêm --reset để xóa và index lại từ đầu)
uv run python -m backend.cli ingest [--reset] [--pdf-dir data/pdfs]

# Hỏi 1 câu đơn lẻ (có streaming)
uv run python -m backend.cli ask "WAFFLED khai thác lỗ hổng gì để vượt qua WAF?"

# Lọc phạm vi tìm kiếm theo tên file hoặc thư mục chủ đề
uv run python -m backend.cli ask "What is CRYSTALS-Kyber?" --source "Quantum Security"

# Hội thoại nhiều lượt (nhớ 5 lượt gần nhất; hỗ trợ /clear, /status, /exit)
uv run python -m backend.cli chat
```

---

## 🧪 Kiểm thử & Đánh giá

### Chạy Lint & Unit/Integration Tests (không cần internet / API key)
```bash
uv run ruff check .
uv run pytest
```

### Chạy bộ đánh giá định lượng (`eval/run_eval.py`, dùng model OpenRouter đã cấu hình trong `.env`)
```bash
# Chỉ benchmark Hit Rate@K (semantic vs keyword vs hybrid)
uv run python -m eval.run_eval --retrieval-only

# Đánh giá đầy đủ và xuất báo cáo ra eval/report.md
uv run python -m eval.run_eval
```

> Bảng kết quả đo bằng cấu hình local cũ đã bị loại bỏ khi chuyển sang OpenRouter — chạy lại lệnh trên (cần `OPENROUTER_API_KEY` và đã `ingest`) để có số liệu mới trong `eval/report.md`.

---

## 🔒 Lưu ý & FAQ

- **Bảo mật API Key & Dữ liệu**: File `.env`, `data/state/` (manifest + cache BM25) và `data/conversations.json` đã được đưa vào `.gitignore`; vectors nằm trên Qdrant local (`data/qdrant_storage/`, đã gitignore). Lưu ý nội dung chunk và câu hỏi được gửi tới OpenRouter khi ingest/hỏi đáp — cân nhắc chính sách dữ liệu của nhà cung cấp model đã chọn (OpenRouter cho phép cấu hình provider routing/data policy theo tài khoản).
- **Đổi Embedding Model / Chunking**: Mỗi embedding model có collection riêng; sau khi đổi model, chạy lại `uv run python -m backend.cli ingest` (hoặc bấm **Index tài liệu** trên Web UI). Tương tự, khi đổi `CHUNKING_STRATEGY`/`SEMANTIC_*` hãy chạy `ingest --reset` vì cách chia chunk cũ không còn khớp với manifest. Lưu ý semantic chunking embed từng câu để tìm điểm ngắt nên lần index đầu tốn thêm một lượt embedding (sau đó ingest tăng dần như cũ).
- **PDF scan / Bảng biểu phức tạp**: Hệ thống tự cảnh báo các trang gần như không có text (nghi scan) và bỏ qua file hỏng/có mật khẩu mà không dừng pipeline. Bảng biểu phức tạp trong PDF có thể bị giảm độ chính xác cấu trúc.
