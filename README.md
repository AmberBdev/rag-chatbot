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

## 🚀 Từ clone đến chạy được dự án

Làm đúng thứ tự các bước dưới đây trên một máy sạch là chạy được toàn bộ hệ thống: Qdrant local (Docker), semantic chunking, hybrid search (dense + BM25) kèm reranker, và web UI. Các mục *Cấu hình OpenRouter*, *Hướng dẫn sử dụng* phía dưới giải thích sâu hơn từng phần.

### Bước 0 — Chuẩn bị công cụ và API key

Cần có:

- **Git**
- **Python 3.11+** và [**uv**](https://docs.astral.sh/uv/getting-started/installation/) — uv tự tạo môi trường ảo `.venv` từ `pyproject.toml`, không cần `pip`/`venv` thủ công
- **Docker + Docker Compose v2** — để chạy Qdrant local ở cổng 6333
- **OpenRouter API key** — tạo tại [openrouter.ai](https://openrouter.ai) (Settings → Keys, dạng `sk-or-v1-...`); đây là key duy nhất bắt buộc, dùng cho cả LLM lẫn embedding

```bash
git --version
uv --version
docker --version && docker compose version
```

### Bước 1 — Clone đúng nhánh và cài dependencies

```bash
# LƯU Ý: code hoàn chỉnh (FastAPI backend + frontend + Qdrant) nằm ở nhánh
# feat/fastapi-qdrant-backend của fork — phải clone/checkout đúng nhánh này.
git clone -b feat/fastapi-qdrant-backend https://github.com/hoangtung386/rag-chatbot.git
cd rag-chatbot

# Cài dependencies (+ extra rerank để bật Cross-Encoder reranker; tải torch khá nặng ở lần đầu)
uv sync --extra rerank
uv run python --version
```

> Nếu không muốn dùng reranker, thay bằng `uv sync` và đặt `USE_RERANK=false` ở Bước 2 — hệ thống vẫn chạy đủ hybrid search, chỉ thiếu bước chấm điểm lại bằng cross-encoder.

### Bước 2 — Tạo `.env` và điền API key

```bash
cp .env.example .env
```

Mở file `.env` và điền/đối chiếu các trường bắt buộc sau (các biến RAG còn lại giữ nguyên mặc định trong mẫu):

| Biến | Giá trị | Ghi chú |
|---|---|---|
| `OPENROUTER_API_KEY` | `sk-or-v1-...` của bạn | **Bắt buộc** — thiếu nó, mọi lệnh ingest/hỏi đáp đều lỗi |
| `QDRANT_URL` | `http://localhost:6333` | Giữ nguyên cho Qdrant local bằng Docker (Bước 3). Để trống `QDRANT_PATH` — nếu điền path thì app dùng Qdrant embedded và bỏ qua URL này |
| `OPENROUTER_LLM_MODEL` | `anthropic/claude-haiku-5.5` | Model chat mặc định trong mẫu; đổi slug tùy ý, không cần sửa code |
| `OPENROUTER_EMBEDDING_MODEL` + `EMBEDDING_DIMENSIONS` | `openai/text-embedding-3-small` + `1536` | Phải khớp nhau. Đổi model embedding = đổi collection Qdrant = phải ingest lại từ đầu (xem Bước 4) |
| `USE_RERANK` | `true` | Chỉ khi đã cài `--extra rerank` ở Bước 1. Giữ nguyên `RERANK_MODEL=BAAI/bge-reranker-v2-m3` |
| `MAX_OUTPUT_TOKENS` | `8192` | Trần độ dài câu trả lời (đã gồm chỉ dẫn trả lời dài trong prompt) |

Lý do chọn các model mặc định được trình bày ở mục *Cấu hình OpenRouter* bên dưới. File `.env` đã nằm trong `.gitignore` — tuyệt đối không commit API key.

### Bước 3 — Chạy Qdrant local bằng Docker

```bash
docker compose up -d
docker compose ps                                              # qdrant phải ở trạng thái Up
curl http://localhost:6333/healthz                             # kỳ vọng: healthz check passed
```

- `docker-compose.yml` ở thư mục gốc định nghĩa service `qdrant/qdrant`: REST + dashboard ở cổng **6333**, gRPC ở 6334, dữ liệu persist tại `./data/qdrant_storage/` (đã gitignore).
- Dashboard trực quan: **http://localhost:6333/dashboard** — xem được collections/points sau khi ingest.
- Dừng Qdrant: `docker compose down` (dữ liệu vẫn còn trong `data/qdrant_storage/`).
- Không dùng Docker vẫn được: chạy server Qdrant bằng binary khác lắng nghe `localhost:6333`, hoặc đặt `QDRANT_PATH=data/qdrant` trong `.env` để dùng Qdrant embedded nhúng trong tiến trình (chủ yếu cho test/offline).

### Bước 4 — Đưa tài liệu vào và build vector database

Repo clone về **chưa có thư mục `data/`** (nội dung tài liệu và dữ liệu vector đều nằm trong `.gitignore`). Tạo thư mục và copy tài liệu vào — hỗ trợ quét đệ quy thư mục con, gồm file **PDF** và **Markdown** (Markdown do OCR sinh ra với heading `## Trang <n>` được giữ nguyên số trang để trích dẫn chính xác):

```bash
mkdir -p data
cp /đường/dẫn/tới/file.pdf data/        # hoặc nhiều file/thư mục con tùy ý
# (máy đã có sẵn dữ liệu ở data/ thì bỏ qua bước copy này)
```

Xây dựng vector database (semantic chunking → embedding → Qdrant + BM25) — chạy **sau khi Qdrant đã lên** ở Bước 3:

```bash
uv run python -m backend.cli ingest
uv run python -m backend.cli status     # kỳ vọng: Indexed: Có, Files/Pages/Chunks > 0, BM25 ready: Có
```

- Lần đầu ingest một corpus lớn tốn thời gian thật (semantic chunking phải embed từng câu để tìm điểm ngắt, rồi embed từng chunk) và một khoản phí embedding nhỏ (mẫu mặc định $0.02/1M token; corpus ~15 MB hết khoảng vài chục cent). Theo dõi tiến độ theo từng file trong terminal.
- Thêm `--reset` (`uv run python -m backend.cli ingest --reset`) khi cần build lại từ đầu: đổi embedding model, đổi `CHUNKING_STRATEGY`/`SEMANTIC_*`, hoặc chuyển backend Qdrant (ví dụ từ embedded `QDRANT_PATH` sang Docker) — vì manifest cũ sẽ khiến các file đã index bị bỏ qua oan.
- Các lần ingest sau là **tăng dần**: chỉ xử lý file mới/thay đổi, tự xóa vector của file đã bị gỡ khỏi thư mục.

### Bước 5 — Chạy web UI và test thử

```bash
uv run rag-serve
```

Mở trình duyệt tại **http://127.0.0.1:8000** (API + tài liệu Swagger tại `/docs`). Kiểm tra nhanh:

1. Gửi một câu hỏi có trong tài liệu — câu trả lời in ra liên tục theo kiểu streaming, kết thúc sẽ được render từ Markdown thành bản xem đẹp kèm mục **Nguồn trích dẫn**.
2. Bấm vào một tên file trong nguồn trích dẫn — popup mở bản xem trước Markdown của trang đó, đoạn được trích bôi vàng và tự cuộn tới vị trí.
3. Mở panel **Cấu hình OpenRouter** ở sidebar — toggle *Bật reranker (Cross-Encoder)* đang bật theo `.env`; thử tắt/bật, đổi retrieval mode (`hybrid`/`semantic`/`keyword`), Top K, lọc theo tài liệu.
4. Câu hỏi đầu tiên sau khi khởi động server có thể chậm ~30 giây vì reranker nạp model `BAAI/bge-reranker-v2-m3` vào RAM (lần đầu còn tải model ~2 GB từ HuggingFace) — các câu sau nhanh bình thường.

Thay cho web UI, dùng CLI trực tiếp (cùng core):

```bash
uv run python -m backend.cli status                 # trạng thái collection/index
uv run python -m backend.cli ask "WAFFLED khai thác lỗ hổng gì để vượt qua WAF?"
uv run python -m backend.cli chat                   # hội thoại nhiều lượt, nhớ 5 lượt gần nhất
```

Dừng: `Ctrl+C` ở terminal chạy `rag-serve`; `docker compose down` để dừng Qdrant.

### Bước 6 (tuỳ chọn) — Chạy kiểm thử

```bash
uv sync            # đảm bảo nhóm dev (pytest, ruff) đã cài
uv run pytest      # unit/integration/API tests — chạy offline, không cần API key
uv run ruff check .
```

### Xử lý lỗi thường gặp

| Triệu chứng | Nguyên nhân & cách khắc phục |
|---|---|
| `Thiếu OPENROUTER_API_KEY trong file .env` | Chưa điền key ở Bước 2 — điền vào `.env` rồi chạy lại (không cần build lại) |
| Không kết nối được Qdrant / kiểm tra collection thất bại | Qdrant chưa chạy — `docker compose up -d`, kiểm tra `curl http://localhost:6333/healthz`; nếu cổng 6333 bị chiếm dụng, đổi port trong `docker-compose.yml` và sửa `QDRANT_URL` tương ứng |
| `status` báo *Indexed: Chưa* dù trước đây đã ingest | Đang đọc nhầm backend Qdrant (ví dụ manifest cũ của `QDRANT_PATH` embedded trong khi `.env` trỏ Docker ở `QDRANT_URL`) — chạy `uv run python -m backend.cli ingest --reset` một lần |
| Đổi embedding model mà tìm kiếm rỗng/lạ | Mỗi model có collection riêng; đổi model hoặc `EMBEDDING_DIMENSIONS` không khớp đều phải `ingest --reset` |
| Log cảnh báo chưa cài `sentence-transformers`, reranker không chạy | Chạy `uv sync --extra rerank`, đặt `USE_RERANK=true`, khởi động lại server |
| Câu trả lời trống nhưng vẫn có trích dẫn | Model LLM trong `.env` không hợp với prompt dài (một số model free trả rỗng) — thử `OPENROUTER_LLM_MODEL=anthropic/claude-haiku-5.5` |
| Web không mở được ở cổng 8000 | Cổng 8000 bị tiến trình khác chiếm — đổi `API_PORT` trong `.env` rồi chạy lại `uv run rag-serve` |
| PDF scan/ảnh không có chữ bị bỏ qua | Hệ thống cảnh báo các trang nghi scan và bỏ qua file hỏng/có mật khẩu mà không dừng pipeline; cần OCR trước (repo có `ocr_service/` cho việc này) |

### Quy trình hằng ngày và cập nhật code

```bash
cd rag-chatbot
git pull                                  # vẫn ở nhánh feat/fastapi-qdrant-backend
docker compose up -d                      # Qdrant local
uv run rag-serve                          # web ở http://127.0.0.1:8000
```

Khi code thay đổi dependencies: chạy lại `uv sync --extra rerank`. Khi đổi embedding model/chunking strategy: chạy lại `uv run python -m backend.cli ingest --reset`. Vector và file state nằm ở `data/qdrant_storage/` + `data/state/` (đều gitignore), không bị `git pull` đụng tới.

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
