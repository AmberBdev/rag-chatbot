# 📚 RAG PDF Chatbot (LangChain)

![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python&logoColor=white)
![LangChain](https://img.shields.io/badge/LangChain-1.x-1C3C3C?logo=langchain&logoColor=white)
![ChromaDB](https://img.shields.io/badge/Vector%20DB-Chroma-orange)
![Streamlit](https://img.shields.io/badge/Web%20UI-Streamlit-FF4B4B?logo=streamlit&logoColor=white)
![Tests](https://img.shields.io/badge/Tests-pytest%20%7C%20ruff-brightgreen)

Hệ thống chatbot hỏi–đáp dựa trên nội dung tài liệu PDF theo kiến trúc **RAG (Retrieval-Augmented Generation)** xây dựng bằng **LangChain**. Hỗ trợ chuyển đổi linh hoạt giữa **API Mode** (Google Gemini, OpenAI, Anthropic) và **Local Mode** (Ollama, HuggingFace) chỉ qua file `.env`, tích hợp **Hybrid Retrieval (Semantic + BM25 tiếng Việt)**, **bộ nhớ hội thoại cửa sổ trượt 5 lượt**, **quản lý đa hội thoại**, **streaming** và **trích dẫn nguồn chính xác đến từng trang**.

> 📖 Xem tài liệu đặc tả kỹ thuật chi tiết tại **[SPEC.md](SPEC.md)**.

---

## ✨ Tính năng nổi bật

- **Chuyển đổi API ↔ Local không sửa code**: Hỗ trợ `MODE=api` (`google`, `openai`, `anthropic`) và `MODE=local` (`ollama`, `huggingface`).
- **Cô lập Vector Store theo Embedding Model**: Mỗi cặp `(mode, provider, embedding_model)` lưu tại một collection riêng trong `data/vectorstore/<collection_id>/`, tránh xung đột vector khi đổi model.
- **Ingestion tăng dần (Incremental)**: Quét đệ quy thư mục PDF bằng PyMuPDF, tự động loại header/footer lặp, chuẩn hóa Unicode NFC, dùng manifest SHA-256 để chỉ index file mới/thay đổi và xóa vector của file bị gỡ.
- **Hybrid Retrieval (RRF + Relevance Gate)**: Kết hợp Chroma MMR/Similarity + `BM25Plus` (tối ưu recall tiếng Việt có dấu/không dấu) qua Weighted Reciprocal Rank Fusion, có cổng lọc độ liên quan (`MIN_RELEVANCE_SCORE`), lọc theo file/chủ đề và tùy chọn Cross-Encoder Rerank (`BAAI/bge-reranker-v2-m3`).
- **Bộ nhớ hội thoại 5 lượt & Query Rewriting**: Cửa sổ trượt giữ tối đa 5 lượt hỏi–đáp gần nhất (tự cắt thêm theo ngân sách token), tự động viết lại câu hỏi nối tiếp thành truy vấn độc lập trước khi tìm kiếm.
- **Bám sát tài liệu & Trích dẫn nguồn**: Từ chối rõ ràng khi tài liệu không có thông tin; luôn trả kèm `[tên_file – trang X]` và đoạn trích ngắn. Phòng chống Prompt Injection cơ bản và tự động che API key trong log.
- **Đầy đủ CLI & Web UI**: Giao diện dòng lệnh (`Typer`) và giao diện Web (`Streamlit`) hỗ trợ streaming token, upload PDF trực tiếp và lưu trữ bền vững nhiều cuộc trò chuyện (`data/conversations.json`).

---

## 🏗️ Kiến trúc tổng quan

```text
                ┌──────────────── INGESTION (offline) ────────────────┐
 PDF files ──►  PyMuPDF ──► Clean (NFC) ──► Split ──► Embeddings ──► Chroma + BM25
                                                          ▲          (+ manifest.json)
                                         (API hoặc Local theo .env)

                ┌──────────────── QUERY (online) ─────────────────────┐
 Câu hỏi ──► (Rewrite theo 5 lượt chat) ──► Hybrid Retriever (RRF) ──► Prompt + <context>
                                            (Chroma MMR + Gate + BM25)         │
                                                                               ▼
                                                                    LLM (API hoặc Local)
                                                                               │
                                                                               ▼
                                                              Câu trả lời + Nguồn [file – trang]
```

---

## 📁 Cấu trúc thư mục

```text
.
├── app/
│   ├── cli.py                 # CLI (Typer): status, ingest, ask, chat
│   └── streamlit_app.py       # Web UI (Streamlit) + Streaming + Multi-conversation
├── src/rag/
│   ├── config.py              # Settings tập trung (pydantic-settings)
│   ├── providers.py           # Factory get_llm() / get_embeddings() (API & Local)
│   ├── ingestion.py           # Load PDF -> Clean -> Split -> Batch Embed -> BM25 sync
│   ├── vectorstore.py         # Quản lý Chroma collection & SHA-256 manifest
│   ├── retriever.py           # HybridRetriever (Chroma MMR + BM25Plus + RRF + Gate + Rerank)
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
├── tests/                     # 22 unit & integration tests (chạy hoàn toàn offline)
├── .env.example               # Mẫu cấu hình môi trường
├── pyproject.toml
├── requirements.txt
├── SPEC.md                    # Tài liệu đặc tả dự án chi tiết
└── PLAN.md                    # Kế hoạch triển khai theo từng Phase
```

---

## 🚀 Cài đặt nhanh

Yêu cầu: **Python 3.10+**.

```bash
# 1. Clone repository
git clone <url-repo-cua-ban>
cd chatbot

# 2. Tạo và kích hoạt môi trường ảo
python3 -m venv .venv
source .venv/bin/activate      # Linux/macOS
# .venv\Scripts\activate       # Windows

# 3. Cài đặt thư viện & package nội bộ
pip install -r requirements.txt
pip install -e . --no-deps

# 4. Tạo file cấu hình từ mẫu
cp .env.example .env
```

*(Tùy chọn)* Nếu muốn dùng embedding HuggingFace cục bộ hoặc Cross-Encoder Rerank (`USE_RERANK=true`):
```bash
pip install langchain-huggingface sentence-transformers
```

---

## ⚙️ Cấu hình & Chạy theo từng Mode

Đặt các file PDF vào thư mục cấu hình bởi `PDF_DIR` trong `.env` (mặc định `data/pdfs` hoặc đường dẫn thư mục PDF của bạn — hỗ trợ quét đệ quy thư mục con).

### Cách A: API Mode với Google Gemini (Miễn phí, nhanh, tiếng Việt tốt)
1. Tạo API key miễn phí tại [Google AI Studio](https://aistudio.google.com/apikey).
2. Cấu hình trong `.env`:
   ```env
   MODE=api
   API_PROVIDER=google
   GOOGLE_API_KEY=AIza...              # cũng hỗ trợ alias GEMINI_API_KEY
   API_LLM_MODEL=gemini-3.5-flash-lite
   API_EMBEDDING_MODEL=models/gemini-embedding-001
   EMBEDDING_BATCH_SIZE=32             # tránh rate limit trên Free Tier
   PDF_DIR=data/pdfs
   ```
3. Index tài liệu và chạy:
   ```bash
   python -m app.cli ingest --mode api --provider google
   python -m app.cli chat --mode api --provider google
   ```

### Cách B: API Mode với OpenAI / Anthropic
```env
MODE=api
API_PROVIDER=openai                   # openai | anthropic
OPENAI_API_KEY=sk-...
API_LLM_MODEL=gpt-4o-mini
API_EMBEDDING_MODEL=text-embedding-3-small
```
> **Lưu ý**: Nếu dùng `API_PROVIDER=anthropic`, cần bổ sung `OPENAI_API_KEY` hoặc `GOOGLE_API_KEY` cho bước tạo embedding (vì Anthropic chưa có API embedding riêng).

### Cách C: Local Mode với Ollama (Hoàn toàn Offline, bảo mật dữ liệu)
1. Cài đặt [Ollama](https://ollama.com/) và tải model:
   ```bash
   ollama pull qwen2.5:7b
   ollama pull bge-m3
   ```
   > **Yêu cầu phần cứng gợi ý**: model 7B lượng tử 4-bit cần khoảng **8 GB RAM/VRAM** (khuyến nghị 16 GB RAM nếu chạy CPU). Với máy cấu hình thấp hơn có thể dùng `qwen2.5:3b`.
2. Cấu hình `.env`:
   ```env
   MODE=local
   LOCAL_BACKEND=ollama
   OLLAMA_BASE_URL=http://localhost:11434
   LOCAL_LLM_MODEL=qwen2.5:7b
   LOCAL_EMBEDDING_MODEL=bge-m3
   ```
3. Index và chạy:
   ```bash
   python -m app.cli ingest --mode local
   python -m app.cli chat --mode local
   ```

---

## 💻 Hướng dẫn sử dụng

### 1. Giao diện Web (Streamlit)
```bash
streamlit run app/streamlit_app.py
```
Các thao tác trực tiếp trên giao diện:
- **Quản lý hội thoại**: Tạo mới, chuyển đổi, đổi tên, xóa cuộc trò chuyện; theo dõi bộ đếm `đang nhớ x/5 lượt`.
- **Cấu hình linh hoạt**: Chuyển `api` ↔ `local`, đổi model, dán API key tạm thời, chọn kiểu truy xuất (`hybrid` / `semantic` / `keyword`), chỉnh `Top K` và lọc theo tài liệu.
- **Quản lý PDF**: Upload trực tiếp nhiều file PDF (tối đa `50 MB/file`), bấm **Index tài liệu** hoặc **Reset & Index**.

### 2. Giao diện dòng lệnh (CLI)
```bash
# Kiểm tra cấu hình & trạng thái collection hiện tại
python -m app.cli status

# Index PDF (chỉ xử lý file mới/đổi; thêm --reset để xóa và index lại từ đầu)
python -m app.cli ingest [--reset] [--mode api|local] [--pdf-dir data/pdfs]

# Hỏi 1 câu đơn lẻ (có streaming)
python -m app.cli ask "WAFFLED khai thác lỗ hổng gì để vượt qua WAF?"

# Lọc phạm vi tìm kiếm theo tên file hoặc thư mục chủ đề
python -m app.cli ask "What is CRYSTALS-Kyber?" --source "Quantum Security"

# Hội thoại nhiều lượt (nhớ 5 lượt gần nhất; hỗ trợ /clear, /status, /exit)
python -m app.cli chat --mode local
```

---

## 🧪 Kiểm thử & Đánh giá

### Chạy Lint & Unit/Integration Tests (không cần internet / API key)
```bash
ruff check .
pytest
```

### Chạy bộ đánh giá định lượng (`eval/run_eval.py`)
```bash
# Chỉ benchmark Hit Rate@K (semantic vs keyword vs hybrid)
python -m eval.run_eval --mode local --retrieval-only

# Đánh giá đầy đủ cả 2 mode và xuất báo cáo ra eval/report.md
python -m eval.run_eval --mode both
```

**Kết quả đánh giá thực nghiệm** trên 22 câu hỏi ([eval/report.md](eval/report.md)):

| Mode | LLM | Embedding | Hit@K Semantic | Hit@K Keyword | Hit@K Hybrid | Correctness | Refusal Rate | Retrieval (ms) | E2E (s) | 5-Turn Memory |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|:---:|
| `local` | `qwen2.5:3b` | `bge-m3` | 93.8% | 81.2% | 93.8% | 93.8% | 100.0% | 79.3 | 1.46 | ✅ |

---

## 🔒 Lưu ý & FAQ

- **Bảo mật API Key & Dữ liệu**: File `.env`, `data/vectorstore/` và `data/conversations.json` đã được đưa vào `.gitignore`. Với tài liệu mật/nội bộ, khuyến nghị dùng **Local Mode (Ollama)** để dữ liệu không rời khỏi máy.
- **Đổi Embedding Model**: Mỗi embedding model có collection riêng; sau khi đổi model, chỉ cần chạy lại `python -m app.cli ingest` cho mode đó.
- **PDF scan / Bảng biểu phức tạp**: Hệ thống tự cảnh báo các trang gần như không có text (nghi scan) và bỏ qua file hỏng/có mật khẩu mà không dừng pipeline. Bảng biểu phức tạp trong PDF có thể bị giảm độ chính xác cấu trúc.
