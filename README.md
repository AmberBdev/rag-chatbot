# 🧠 Knowledge-Graph RAG Chatbot (LightRAG + OpenRouter)

![Python](https://img.shields.io/badge/Python-3.11%2B-blue?logo=python&logoColor=white)
![LightRAG](https://img.shields.io/badge/Retrieval-LightRAG%20KG-6f42c1)
![FastAPI](https://img.shields.io/badge/API-FastAPI-009688?logo=fastapi&logoColor=white)
![Tests](https://img.shields.io/badge/Tests-pytest%20%7C%20ruff-brightgreen)

Chatbot hỏi–đáp trên bộ tài liệu **Dược lý học & Kháng sinh lâm sàng** (40 tài liệu Markdown OCR).
Phần truy xuất dùng **knowledge graph** do dự án
[Build-knowledge-graph](../Build-knowledge-graph) xây sẵn bằng LightRAG
(40 tài liệu, 5.460 chunk, 42.120 thực thể, 103.386 quan hệ). Chatbot tự sinh câu trả lời
bằng LLM qua OpenRouter, có bộ nhớ hội thoại 5 lượt, streaming và trích dẫn chính xác đến từng trang.

Dự án trước đây là naive RAG (Qdrant + BM25). Lịch sử chuyển đổi nằm trong `UPGRADE_KG_RAG.md`.

---

## ✨ Tính năng

- **Truy xuất trên đồ thị tri thức (LightRAG)**: các mode `mix` (mặc định: đồ thị + vector chunk),
  `local` (theo thực thể), `global` (theo quan hệ), `hybrid` (local + global) và `naive` (chỉ vector chunk).
  LightRAG chỉ làm phần truy xuất (`aquery_data`); chatbot tự sinh câu trả lời.
- **Trích dẫn theo trang**: số trang của từng chunk được suy ra từ heading `## Trang N` / `## Page N`
  của tài liệu gốc (5.460/5.460 chunk) và lưu cache ở `data/kg_storage/chunk_pages.json`.
  Chunk phủ nhiều trang hiển thị dạng `trang 12–13`.
- **Hiển thị thực thể & quan hệ đã dùng** dưới mỗi câu trả lời (gập/mở được), kèm nút
  "Xem trên đồ thị". Bấm vào tên thực thể sẽ mở vùng lân cận của nó trên đồ thị.
- **Tab "Đồ thị tri thức"**: tìm thực thể, chọn độ sâu và số nút tối đa, xem tổng quan các thực thể
  nhiều liên kết nhất, bấm nút/cạnh để xem mô tả và nguồn tài liệu, bấm đúp để mở rộng.
  Link trực tiếp: `/#graph` (tổng quan) hoặc `/#graph=Vancomycin`. Tab này chỉ đọc đồ thị trong RAM,
  không gọi LLM hay embedding nên không tốn phí.
- **Bộ nhớ 5 lượt & viết lại câu hỏi**: câu hỏi nối tiếp ("nó có gây độc thận không") được viết lại
  thành câu độc lập trước khi truy xuất.
- **Bám sát tài liệu**: từ chối rõ ràng khi không có thông tin, bỏ qua lệnh nằm trong tài liệu,
  che API key trong log.
- **Popup xem trích dẫn**: render trang Markdown gốc, tô vàng đúng đoạn chunk được trích (chunk của
  LightRAG là nguyên văn Markdown gốc, nên đoạn tô sáng khớp chính xác).
- **Web UI + REST/SSE API + CLI** dùng chung một core.

---

## 🏗 Kiến trúc

```text
Câu hỏi ──► Rewrite theo 5 lượt chat (LLM)
        ──► KGRetriever ──► LightRAG.aquery_data(mode)          [src/lightrag, vendored]
                              ├─ keywords high/low level (LLM)
                              ├─ entities   ← vdb_entities + graph
                              ├─ relations  ← vdb_relationships + graph
                              └─ chunks     ← vdb_chunks + chunk của entity/relation
        ──► format_context: [Thực thể] + [Quan hệ] + [Đoạn tài liệu [n] (file, trang)]
        ──► Prompt QA grounded ──► LLM OpenRouter (streaming SSE)
        ──► Citations (chunk_pages.json) + thực thể/quan hệ ──► UI / CLI
```

LightRAG chạy trên **một event loop riêng ở thread nền** (`rag.kg.engine.KGEngine`) vì storage của
nó gắn với loop đã khởi tạo, còn backend FastAPI và CLI là đồng bộ. Chatbot mở KG ở chế độ chỉ đọc:
không insert/delete, tắt LLM cache, nên file trong `data/kg_storage/` không bị sửa.

---

## 📁 Cấu trúc thư mục

```text
.
├── backend/                    # FastAPI backend + CLI
│   ├── main.py                 # create_app(): lifespan nạp KG nền, routers, phục vụ frontend/
│   ├── state.py                # AppState: KGEngine dùng chung, hội thoại, bộ nhớ, cache LLM
│   ├── schemas.py              # Request/response models
│   ├── cli.py                  # rag-cli: status, build-pages, ask, chat
│   ├── errors.py               # Map lỗi KG → HTTP (503 khi KG đang nạp, 502 khi truy vấn lỗi)
│   └── routers/                # meta, conversations, chat (SSE), documents (preview), graph (explorer)
├── frontend/                   # HTML/CSS/JS thuần, không cần build
│   ├── app.js                  # Chat, hội thoại, trích dẫn
│   ├── graph.js                # Tab đồ thị tri thức
│   └── vendor/vis-network.min.js  # vis-network 9.1.9 (Apache-2.0/MIT), nạp khi mở tab đồ thị
├── src/
│   ├── rag/
│   │   ├── config.py           # Settings (pydantic-settings, biến KG_*)
│   │   ├── kg/
│   │   │   ├── engine.py       # KGEngine: vòng đời LightRAG, event loop riêng, query_data/stats/subgraph
│   │   │   ├── graph_view.py   # Subgraph LightRAG → JSON gọn cho trình xem đồ thị
│   │   │   ├── models.py       # KGContext/KGEntity/KGRelation/KGChunk + clean_graph_text (<SEP>)
│   │   │   ├── retriever.py    # KGRetriever: kết quả aquery_data → KGContext (kèm số trang)
│   │   │   └── pages.py        # Số trang cho chunk (## Trang N / ## Page N) + cache
│   │   ├── chain.py            # RAGChatbot: rewrite → retrieve → answer (ask/stream)
│   │   ├── context.py          # Định dạng ngữ cảnh 3 phần cho prompt
│   │   ├── citations.py        # Citation, khử trùng lặp, nhãn trang
│   │   ├── prompts.py          # Prompt rewrite (few-shot dược lý) & QA grounded
│   │   ├── language.py         # Nhận diện tiếng Việt/Anh, câu từ chối
│   │   ├── memory.py           # Cửa sổ trượt 5 lượt / 2000 tokens (thread-safe)
│   │   ├── conversations.py    # Lưu đa hội thoại (JSON atomic write, khoá RLock)
│   │   ├── markdown.py         # Renderer Markdown an toàn + highlight cân bằng thẻ
│   │   ├── preview.py          # Popup xem trang được trích dẫn
│   │   ├── providers.py        # ChatOpenAI qua OpenRouter
│   │   └── log.py              # Logging + che API key
│   └── lightrag/               # Bản copy thư viện LightRAG 1.5.7 từ Build-knowledge-graph (MIT, xem LICENSE)
├── eval/                       # questions.jsonl + run_eval.py (Hit@K theo mode, correctness, refusal)
├── tests/                      # Unit/API tests offline + 1 integration test (opt-in)
├── data/                       # (gitignored) tài liệu .md, kg_storage/, conversations.json
├── .env.example
└── pyproject.toml
```

`src/lightrag/` là bản copy thư viện của fork, bỏ phần server/WebUI (`api/`), `tools/`, `evaluation/`.
Ruff không lint thư mục này để giữ nguyên code gốc.

---

## 🚀 Cài đặt và chạy

### 1. Cài dependencies

```bash
cd rag-chatbot
uv sync
```

### 2. Cấu hình `.env`

```bash
cp .env.example .env     # rồi điền OPENROUTER_API_KEY=sk-or-v1-...
```

| Biến | Mặc định | Ghi chú |
|---|---|---|
| `OPENROUTER_API_KEY` | — | **Bắt buộc**: dùng cho LLM trả lời, LLM trích keyword và embedding truy vấn |
| `OPENROUTER_LLM_MODEL` | `anthropic/claude-haiku-5.5` | LLM trả lời |
| `KG_KEYWORD_LLM_MODEL` | (trống = LLM trả lời) | LLM trích keyword trước mỗi truy vấn |
| `KG_EMBEDDING_MODEL` / `KG_EMBEDDING_DIM` | `perplexity/pplx-embed-v2-context-0.6b` / `1024` | **Phải trùng** cấu hình lúc build KG |
| `KG_QUERY_INPUT_TYPE` / `KG_DOCUMENT_INPUT_TYPE` | `query` / `document` | Embedding bất đối xứng (trường `input_type` của OpenRouter) |
| `KG_QUERY_MODE` | `mix` | `mix` \| `local` \| `global` \| `hybrid` \| `naive` |
| `KG_CHUNK_TOP_K` / `KG_TOP_K` | `10` / `40` | Số chunk ngữ cảnh / số thực thể–quan hệ lấy từ đồ thị |
| `KG_WORKING_DIR` | `data/kg_storage` | Thư mục output LightRAG |
| `DOCS_DIR` | `data` | Tài liệu Markdown gốc cho popup trích dẫn |
| `MAX_RETRIES` | `3` | Số lần retry của ChatOpenAI (lớp retry duy nhất cho LLM trả lời) |
| `API_CORS_ORIGINS` | `[]` (tắt CORS) | JSON list origin được phép gọi API từ trình duyệt, ví dụ `["http://localhost:5173"]` |

### 3. Đưa knowledge graph vào dự án

**Nhận dự án từ người khác (không có Build-knowledge-graph):** `data/` không nằm trong git. Xin gói
`rag-chatbot-data.zip` (~630 MB, chứa 40 file `.md` và `data/kg_storage/`) rồi giải nén ở thư mục gốc repo:

```bash
unzip rag-chatbot-data.zip        # tạo data/*.md và data/kg_storage/ (12 file)
uv run rag-cli status             # kỳ vọng: 40 / 5460 / 42120 / 103386
```

Gói này không có `kv_store_llm_response_cache.json` (392 MB, cache LLM lúc build KG). Chatbot không cần
file này. Nó chỉ cần khi nạp thêm tài liệu vào KG bên Build-knowledge-graph.

KG được build trong dự án **Build-knowledge-graph** (`./scripts/build_duoc_ly_kg.sh`), không build trong chatbot.
Nếu có sẵn dự án đó trên máy, copy output sang (giữ bản gốc):

```bash
rsync -a --exclude scan_spool ../Build-knowledge-graph/rag_storage_duoc_ly/ data/kg_storage/
uv run rag-cli build-pages        # tính số trang cho chunk (~1 giây; server cũng tự tính khi thiếu)
uv run rag-cli status             # kỳ vọng: 40 tài liệu / 5460 chunk / 42120 thực thể / 103386 quan hệ
```

Tài liệu Markdown gốc (dùng cho popup trích dẫn) đặt ở `data/*.md`. Đó cũng là bộ file đầu vào của
Build-knowledge-graph, tên file phải trùng `file_path` trong KG.

### 4. Chạy web UI

```bash
uv run rag-serve          # http://127.0.0.1:8000   (Swagger: /docs)
```

- Khi khởi động, server nạp KG ở thread nền mất khoảng 20–30 giây. Trong lúc đó `/api/status` trả
  `state: loading` và câu hỏi nhận HTTP 503. Sidebar tự cập nhật khi KG sẵn sàng.
- **RAM**: tiến trình chiếm khoảng 3–4 GB sau khi nạp KG. Chỉ chạy **một** worker, và không chạy
  `lightrag-server` của Build-knowledge-graph song song trên máy 7 GB RAM.
- Nếu `.env` không có API key, KG sẽ nạp ở câu hỏi đầu tiên có key dán từ giao diện.
- Frontend được phục vụ cùng origin với API nên mặc định không cần CORS. Nếu chạy frontend ở port khác
  (dev server riêng), thêm origin đó vào `API_CORS_ORIGINS`. Không dùng `["*"]`: mọi website khác sẽ gọi
  được API và tiêu API key trong `.env`.

API của trình xem đồ thị (xem thêm ở `/docs`):

| Endpoint | Mô tả |
|---|---|
| `GET /api/graph/labels?q=&limit=20` | Tên thực thể chứa `q`; để trống `q` thì trả các thực thể nhiều liên kết nhất |
| `GET /api/graph/subgraph?label=*&max_depth=2&max_nodes=150` | Vùng lân cận của `label` (`*` = tổng quan), tối đa 1000 nút |
| `GET /api/graph/entities?name=A&name=B` | Loại, mô tả, nguồn của các thực thể theo tên |

### 5. CLI

```bash
uv run rag-cli status
uv run rag-cli ask "Cơ chế kháng vancomycin của Enterococcus là gì?"
uv run rag-cli ask "What is the mechanism of action of beta-lactams?" --mode local --top-k 5
uv run rag-cli chat                 # nhiều lượt, nhớ 5 lượt; /clear, /status, /exit
uv run rag-cli build-pages --force  # tính lại số trang sau khi copy KG mới
```

Mỗi lệnh `ask`/`chat`/`status` tự nạp KG (khoảng 20 giây) rồi giải phóng khi kết thúc.

---

## 🔄 Cập nhật knowledge graph (thêm tài liệu)

Phiên bản này **không** hỗ trợ upload/ingest tài liệu từ chatbot. Quy trình:

1. Thêm file `.md` vào `INPUT_DIR` của Build-knowledge-graph rồi chạy `./scripts/build_duoc_ly_kg.sh`.
2. Dừng `lightrag-server`, dừng `rag-serve`.
3. Copy lại output: `rsync -a --delete --exclude scan_spool ../Build-knowledge-graph/rag_storage_duoc_ly/ data/kg_storage/`.
   `--delete` sẽ xoá `chunk_pages.json`; file này tự sinh lại.
4. Copy file `.md` mới vào `data/` (cho popup trích dẫn), rồi `uv run rag-cli build-pages` và `uv run rag-serve`.

Đổi model embedding nghĩa là phải build lại toàn bộ KG bên Build-knowledge-graph, và cập nhật `KG_EMBEDDING_*` cho khớp.

---

## 🧪 Kiểm thử & đánh giá

```bash
uv run ruff check . && uv run ruff format --check .
uv run pytest                                          # offline, không cần API key/KG
RUN_KG_INTEGRATION=1 uv run pytest -m integration -s   # chạy trên KG thật (tốn vài cent)
uv run python -m eval.run_eval --retrieval-only        # Hit@K (file + trang) cho 5 mode
uv run python -m eval.run_eval                         # + correctness, refusal, bộ nhớ → eval/report.md
```

---

## 🔒 Lưu ý

- `.env`, `data/` (tài liệu, `kg_storage/`, `conversations.json`) đều nằm trong `.gitignore`.
- Câu hỏi, keyword và đoạn ngữ cảnh được gửi tới OpenRouter. Hãy cân nhắc chính sách dữ liệu của
  nhà cung cấp model đã chọn.
- Nội dung y khoa trả về chỉ mang tính tham khảo từ tài liệu, không thay thế chỉ định của bác sĩ.
