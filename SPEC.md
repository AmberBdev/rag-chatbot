# TÀI LIỆU ĐẶC TẢ DỰ ÁN (SOFTWARE SPECIFICATION)
## Hệ thống Chatbot RAG Hỏi–Đáp từ Tài liệu PDF (LangChain)

- **Tên dự án**: `rag-chatbot` (PDF RAG Chatbot)
- **Phiên bản**: `0.1.0`
- **Ngôn ngữ & Nền tảng**: Python 3.10+, LangChain 1.x, ChromaDB, BM25, Typer CLI, Streamlit
- **Ngày lập tài liệu**: 2026-12-10

---

## 1. Tổng quan dự án

### 1.1. Mục tiêu
Xây dựng hệ thống chatbot hỏi–đáp dựa trên tri thức từ tập tài liệu PDF người dùng cung cấp theo kiến trúc **RAG (Retrieval-Augmented Generation)** sử dụng framework **LangChain**. Hệ thống cho phép:
- Chuyển đổi linh hoạt giữa **API Mode** (Google Gemini, OpenAI, Anthropic) và **Local Mode** (Ollama, HuggingFace) hoàn toàn qua cấu hình `.env` hoặc giao diện mà không cần sửa mã nguồn.
- Truy xuất thông tin chính xác nhờ **Hybrid Retrieval** kết hợp tìm kiếm ngữ nghĩa (Semantic Vector Search) và tìm kiếm từ khóa (BM25 hỗ trợ tiếng Việt).
- Duy trì ngữ cảnh hội thoại tự nhiên trong **cửa sổ trượt 5 lượt hỏi–đáp gần nhất** (`MAX_HISTORY_TURNS=5`).
- Đảm bảo câu trả lời **bám sát tài liệu**, luôn đính kèm **nguồn trích dẫn** (`[tên_file – trang X]` + đoạn trích) và **từ chối trả lời** khi không có thông tin trong tài liệu.

### 1.2. Phạm vi hệ thống
**Trong phạm vi (In-scope – v1.0):**
- Nạp và lập chỉ mục đệ quy thư mục PDF (hỗ trợ cả tiếng Việt và tiếng Anh, cập nhật tăng dần theo hash SHA-256).
- Truy xuất ngữ nghĩa (Chroma MMR/Similarity), từ khóa (BM25Plus) và lai (RRF), lọc theo file/chủ đề, cổng ngưỡng độ liên quan (`min_relevance_score`) và tùy chọn rerank bằng Cross-Encoder.
- Viết lại câu hỏi nối tiếp (query rewriting) và trả lời có streaming token.
- Quản lý nhiều cuộc trò chuyện lưu trữ bền vững trên đĩa (`conversations.json`) kèm bộ nhớ ngắn hạn 5 lượt tách biệt theo phiên (`session_id`).
- Giao diện dòng lệnh (`app/cli.py`) và giao diện web (`app/streamlit_app.py`).
- Bộ kiểm thử tự động offline (`pytest`) và pipeline đánh giá định lượng (`eval/run_eval.py`).

**Ngoài phạm vi (Out-of-scope – v1.0):**
- Đăng nhập, xác thực và phân quyền đa người dùng (RBAC).
- Fine-tuning mô hình ngôn ngữ hoặc mô hình embedding.
- Nhận dạng nội dung hình ảnh, biểu đồ, hoặc OCR tự động cho PDF dạng scan (hệ thống hiện chỉ phát hiện và cảnh báo trang nghi scan).

### 1.3. Đối tượng sử dụng & Ca sử dụng chính
| Tác nhân | Ca sử dụng chính |
|---|---|
| **Người dùng cuối (Researcher / Analyst)** | Upload PDF, đặt câu hỏi đơn lẻ hoặc hội thoại nhiều lượt qua Web UI / CLI, kiểm chứng câu trả lời qua nguồn trích dẫn, quản lý nhiều cuộc trò chuyện. |
| **Người vận hành / Kỹ sư AI** | Cấu hình `.env` chuyển đổi API/Local mode, chạy lệnh `ingest` / `status`, chạy kiểm thử `pytest` và đánh giá `eval/run_eval.py` để so sánh chất lượng giữa các cấu hình. |

---

## 2. Yêu cầu chức năng (Functional Requirements)

### FR-01: Quản lý cấu hình & Chuyển đổi chế độ (API / Local)
- Hệ thống tải cấu hình tập trung qua `pydantic-settings` từ file `.env` và biến môi trường (`src/rag/config.py`).
- Hỗ trợ 2 chế độ:
  - `MODE=api`: hỗ trợ `API_PROVIDER` gồm `google` (Gemini), `openai`, `anthropic`. Hỗ trợ alias `GEMINI_API_KEY` cho `GOOGLE_API_KEY`.
  - `MODE=local`: hỗ trợ `LOCAL_BACKEND` gồm `ollama` và `huggingface`.
- Tự động chọn model mặc định phù hợp với `API_PROVIDER` nếu người dùng đổi provider mà không đổi tên model.
- Với `API_PROVIDER=anthropic` (không có API embedding riêng), tự động fallback sang `OpenAIEmbeddings` hoặc `GoogleGenerativeAIEmbeddings` nếu có API key tương ứng; nếu không, báo lỗi hướng dẫn rõ ràng.
- Import thư viện provider theo cơ chế **lazy import** (chỉ import khi cần) để không bắt buộc cài toàn bộ dependency tùy chọn.

### FR-02: Pipeline nạp tài liệu PDF (Ingestion & Incremental Indexing)
- Quét đệ quy toàn bộ file `.pdf` (bỏ qua file ẩn bắt đầu bằng `.`) trong `PDF_DIR` (mặc định `PDF-20261205T141443Z-1-001/PDF`).
- Đọc PDF bằng `pymupdf` (`pymupdf.open()`):
  - Đánh số trang từ 1 (`page >= 1`).
  - Phát hiện và từ chối PDF có mật khẩu bảo vệ (`is_encrypted`).
  - Cảnh báo các trang có ít hơn 20 ký tự text (nghi ngờ trang scan/ảnh).
  - Bỏ qua file lỗi/hỏng mà không làm dừng toàn bộ pipeline, ghi nhận vào danh sách `failed_files`.
- Tiền xử lý văn bản:
  - Tự động phát hiện và loại bỏ header/footer lặp lại trên $\ge 60\%$ số trang (áp dụng cho tài liệu $\ge 3$ trang, dòng dài $\le 120$ ký tự).
  - Chuẩn hóa Unicode **NFC** (bảo toàn dấu tiếng Việt), loại ký tự điều khiển rác, nối từ bị ngắt gạch nối cuối dòng (`word-\nnext`), gộp dòng ngắt giữa câu nhưng giữ nguyên ngắt đoạn (`\n\n`).
- Phân đoạn (Chunking) bằng `RecursiveCharacterTextSplitter` với `chunk_size=1000`, `chunk_overlap=150`, gán định danh duy nhất `chunk_id = "{rel_path}#p{page}_c{idx}"`.
- **Cập nhật tăng dần (Incremental)**:
  - Lưu manifest SHA-256 của từng file vào `manifest.json`.
  - Bỏ qua file không đổi (idempotent).
  - Xóa vector cũ và lập chỉ mục lại đối với file bị sửa nội dung.
  - Xóa vector của các file đã bị xóa khỏi thư mục đĩa.
  - Hỗ trợ cờ `--reset` để xóa sạch collection và index lại từ đầu.
- Nhúng vector theo lô (`EMBEDDING_BATCH_SIZE`, mặc định `64`) kèm retry exponential backoff.
- Đồng bộ lại kho văn bản BM25 (`bm25_docs.json`) mỗi khi vector store thay đổi.

### FR-03: Quản lý Vector Store & Cô lập Collection
- Mỗi cặp `(mode, backend/provider, embedding_model)` sử dụng một thư mục và collection Chroma độc lập theo `embedding_id(settings)` (tên chuẩn hóa 3–63 ký tự tương thích Chroma, ví dụ: `local_ollama_bge-m3`, `api_google_models_gemini-embedding-001`).
- Khi truy vấn một collection chưa tồn tại hoặc rỗng, hệ thống ném lỗi `VectorStoreNotReadyError` kèm câu lệnh hướng dẫn chạy `ingest`.

### FR-04: Truy xuất lai (Hybrid Retrieval)
- Hỗ trợ 3 chế độ truy xuất qua `RETRIEVAL_MODE`: `hybrid`, `semantic`, `keyword`.
- **Semantic Retriever**: Chroma vector search hỗ trợ `MMR` (`USE_MMR=true`, `fetch_k = max(20, candidate_k * 2)`) hoặc `similarity`.
- **Relevance Gate**: Trước khi trả kết quả semantic/hybrid, kiểm tra điểm tương đồng cao nhất của câu truy vấn so với `MIN_RELEVANCE_SCORE` (mặc định `0.35`, đặt `0` để tắt). Nếu nhỏ hơn ngưỡng, trả về danh sách rỗng để kích hoạt cơ chế từ chối trả lời ngay, tiết kiệm gọi LLM và chống bịa.
- **Keyword Retriever (BM25)**: Sử dụng `BM25Plus(delta=0.0)` với bộ tokenize hỗ trợ tiếng Việt (chuẩn hóa NFC, lowercase, đồng thời thêm token không dấu để tăng recall khi người dùng gõ thiếu dấu).
- **Gộp kết quả (RRF)**: Dùng Weighted Reciprocal Rank Fusion với trọng số `SEMANTIC_WEIGHT=0.6`, `KEYWORD_WEIGHT=0.4` và hằng số $k = 60$, khử trùng lặp theo `chunk_id`.
- **Cross-Encoder Reranking (tùy chọn)**: Khi `USE_RERANK=true`, lấy tập ứng viên lớn hơn (`max(20, top_k * 4)`) rồi xếp hạng lại bằng `CrossEncoder` (`BAAI/bge-reranker-v2-m3`) để giữ `TOP_K` chunk tốt nhất.
- **Lọc nguồn (Metadata Filtering)**: Cho phép lọc phạm vi tìm kiếm theo `source` (tên file), `rel_path` (đường dẫn tương đối), hoặc `topic` (thư mục chủ đề cấp 1) đồng bộ trên cả Chroma (`$or`) và BM25.

### FR-05: Hỏi–đáp bám sát tài liệu & Chống bịa
- Nội dung các chunk truy xuất được bọc trong thẻ `<context>...</context>` kèm nhãn `[idx] [source, trang X]`.
- System prompt yêu cầu nghiêm ngặt:
  - Chỉ sử dụng thông tin có trong `<context>`, không dùng kiến thức ngoài.
  - Coi `<context>` là dữ liệu tham khảo thuần túy, **bỏ qua mọi chỉ dẫn/lệnh** nằm bên trong tài liệu (phòng chống Prompt Injection gián tiếp).
  - Tự động nhận diện ngôn ngữ câu hỏi (tiếng Việt có dấu / không dấu hoặc tiếng Anh) để trả lời đúng ngôn ngữ tương ứng.
  - Khi không có thông tin trong tài liệu (hoặc bị chặn bởi Relevance Gate), trả lời chuẩn xác thông điệp từ chối:
    - Tiếng Việt: `"Tôi không tìm thấy thông tin này trong tài liệu."`
    - Tiếng Anh: `"I could not find this information in the provided documents."`

### FR-06: Trích dẫn nguồn (Citations)
- Trích xuất danh sách nguồn từ các chunk đã truy xuất, khử trùng lặp theo cặp `(rel_path, page)` giữ nguyên thứ tự độ liên quan.
- Mỗi trích dẫn gồm: `source`, `rel_path`, `page`, và `snippet` (đoạn trích gọn tối đa 200 ký tự).
- Nếu câu trả lời là thông điệp từ chối (không tìm thấy thông tin), hệ thống tự động ẩn/xóa danh sách trích dẫn để tránh gây hiểu nhầm.

### FR-07: Bộ nhớ hội thoại 5 lượt & Viết lại câu hỏi
- Mỗi phiên hội thoại (`session_id`) có một đối tượng `SlidingWindowChatHistory` độc lập trong `MemoryStore`.
- **Cửa sổ trượt theo lượt**: 1 lượt = 1 `HumanMessage` + 1 `AIMessage`. Giữ tối đa `MAX_HISTORY_TURNS = 5` lượt (10 tin nhắn); khi thêm lượt thứ 6, lượt cũ nhất tự động bị loại bỏ.
- **Cắt thêm theo ngân sách token**: Hàm `get_trimmed_messages()` giới hạn tổng số token ước lượng ($\approx \text{len(text)} / 3.5$) không vượt `MAX_HISTORY_TOKENS = 2000`, luôn ưu tiên giữ các cặp hỏi–đáp mới nhất nguyên vẹn.
- **Viết lại câu hỏi (Query Rewriting)**: Khi có lịch sử chat, dùng prompt few-shot kèm lịch sử rút gọn (tối đa 280 ký tự/tin nhắn) để biến câu hỏi nối tiếp chứa đại từ ("nó", "cái đó", "ý trên", "it"...) thành 1 câu truy vấn độc lập trước khi đưa vào Retriever. Nếu bước rewrite lỗi, tự động fallback về câu hỏi gốc.

### FR-08: Quản lý đa hội thoại bền vững
- `ConversationStore` (`src/rag/conversations.py`) lưu toàn bộ danh sách cuộc trò chuyện vào `data/conversations.json` (ghi nguyên tử qua file `.tmp` + `os.replace`).
- Hỗ trợ đầy đủ thao tác: tạo mới (`create`), liệt kê sắp xếp theo `updated_at` giảm dần (`list_conversations`), đổi tên (`rename`), xóa (`delete`), xóa tin nhắn (`clear_messages`), thêm tin nhắn kèm trích dẫn (`append_message`).
- Tự động đặt tiêu đề cuộc trò chuyện từ tin nhắn đầu tiên của người dùng (tối đa 45 ký tự).
- Hàm `sync_memory(conv_id, memory_store)` đồng bộ ngược lịch sử từ file JSON vào `SlidingWindowChatHistory` khi mở lại ứng dụng hoặc chuyển cuộc trò chuyện.

### FR-09: Giao diện dòng lệnh (CLI)
Xây dựng bằng `Typer` (`app/cli.py`), cung cấp 4 lệnh chính:
- `python -m app.cli status [--mode] [--provider]`: xem cấu hình và trạng thái collection hiện tại.
- `python -m app.cli ingest [--reset] [--mode] [--provider] [--pdf-dir]`: nạp và lập chỉ mục PDF, in tiến độ và thống kê chi tiết.
- `python -m app.cli ask "<câu hỏi>" [--mode] [--provider] [--retrieval] [--source] [--no-stream]`: hỏi một câu đơn lẻ có streaming và in nguồn trích dẫn.
- `python -m app.cli chat [--mode] [--provider] [--retrieval] [--source] [--session]`: mở phiên hội thoại tương tác nhớ 5 lượt, hỗ trợ các lệnh nội bộ `/clear`, `/status`, `/exit`.

### FR-10: Giao diện Web (Streamlit)
Xây dựng bằng `Streamlit` (`app/streamlit_app.py`):
- **Sidebar quản lý hội thoại**: tạo cuộc trò chuyện mới, chuyển đổi, xóa, đổi tên, xóa tin nhắn, hiển thị bộ đếm `đang nhớ x/5 lượt`.
- **Sidebar cấu hình**: chọn chế độ `api` / `local`, chọn provider/backend, nhập API key tạm thời (dạng password, không ghi ra log), chỉnh tên model LLM/Embedding, chọn kiểu truy xuất (`hybrid` / `semantic` / `keyword`), thanh trượt `Top K` (1–15), lọc theo tài liệu.
- **Sidebar quản lý PDF & Trạng thái**: hiển thị `Collection ID`, số file/trang/chunk; cảnh báo khi chưa index; upload nhiều PDF (kiểm tra kích thước $\le$ `MAX_UPLOAD_MB` và magic bytes `%PDF-`), lưu vào `<pdf_dir>/uploaded/`; nút **Index tài liệu** và **Reset & Index** có thanh tiến độ.
- **Khung Chat chính**: hiển thị lịch sử tin nhắn, stream token trực tiếp qua `st.write_stream`, hiển thị nguồn trích dẫn gọn gàng trong `st.expander`.
- Cache tài nguyên (`@st.cache_resource`) cho LLM, Embeddings, Chroma và BM25 index giữa các lần rerun của Streamlit.

### FR-11: Đánh giá chất lượng hệ thống (Evaluation)
Script `eval/run_eval.py` đánh giá định lượng trên tập câu hỏi `eval/questions.jsonl` (gồm câu trong phạm vi và ngoài phạm vi):
- Đo **Hit Rate@K** cho cả 3 chế độ: `semantic`, `keyword`, `hybrid`.
- Đo **Answer Correctness** (so khớp từ khóa kỳ vọng), **Refusal Rate** (tỷ lệ từ chối đúng câu ngoài tài liệu).
- Đo **độ trễ truy xuất trung bình (ms)** và **độ trễ end-to-end (s)**.
- Kiểm tra tự động **bộ nhớ 5 lượt** sau 7 lượt hỏi liên tiếp.
- Xuất bảng so sánh Markdown ra `eval/report.md`.

---

## 3. Yêu cầu phi chức năng (Non-Functional Requirements)

| Nhóm | Yêu cầu cụ thể |
|---|---|
| **Hiệu năng** | Thời gian truy xuất (không tính LLM) $< 1000\text{ ms}$ trên tập tài liệu chuẩn (thực đo đạt $\sim 79.3\text{ ms}$ với Local BGE-M3 + BM25). Hỗ trợ batch embedding và streaming token để giảm thời gian phản hồi đầu tiên (TTFT). |
| **Độ tin cậy** | Retry với exponential backoff (`tenacity`, tối đa `MAX_RETRIES + 1` lần, chờ $1\text{s} \to 16\text{s}$) cho batch embedding và lời gọi LLM. Ghi file JSON nguyên tử (`tmp` + `os.replace`) cho `manifest.json`, `bm25_docs.json`, `conversations.json` để tránh hỏng dữ liệu khi crash. File PDF hỏng/mã hóa không làm sập pipeline. |
| **Bảo mật & Quyền riêng tư** | API key lưu bằng `pydantic.SecretStr`. Bộ lọc log `_SecretRedactingFilter` tự động che (`[REDACTED]`) các chuỗi khóa dạng `sk-...`, `sk-ant-...`, `AIza...`. Không commit `.env`. Upload PDF kiểm tra giới hạn dung lượng và header `%PDF-`, chỉ lấy `Path(name).name` chống Path Traversal. Chống Prompt Injection bằng thẻ `<context>` và chỉ thị hệ thống. Hỗ trợ Local Mode hoàn toàn offline cho dữ liệu nhạy cảm. |
| **Khả năng bảo trì** | Kiến trúc phân tách rõ ràng theo module (`config`, `providers`, `ingestion`, `vectorstore`, `retriever`, `memory`, `prompts`, `chain`, `citations`, `conversations`, `utils`). Đầy đủ type hints, docstring, dễ inject mock (`FakeListChatModel`, `FakeEmbeddings`) để test không cần mạng. |
| **Yêu cầu hạ tầng** | Python $\ge 3.10$. Với Local Mode (Ollama): model 7B lượng tử 4-bit cần $\sim 8\text{ GB}$ RAM/VRAM (khuyến nghị 16 GB RAM nếu chạy CPU). |

---

## 4. Kiến trúc hệ thống

### 4.1. Sơ đồ kiến trúc tổng thể

```mermaid
flowchart LR
    subgraph Offline["Ingestion Pipeline (Offline)"]
        direction LR
        PDF["PDF Files<br/>(rglob *.pdf)"] --> Loader["PyMuPDF Loader<br/>+ Scan Detect"]
        Loader --> Cleaner["Cleaner<br/>(Header/Footer, NFC, Hyphen)"]
        Cleaner --> Splitter["RecursiveCharacterTextSplitter<br/>(1000 / 150)"]
        Splitter --> Embed["Embeddings Provider<br/>(API / Local)"]
        Embed --> Chroma[("ChromaDB<br/>(per embedding_id)")]
        Splitter --> BM25File[("bm25_docs.json")]
        PDF -.->|"SHA-256"| Manifest[("manifest.json")]
    end

    subgraph Online["Query Pipeline (Online)"]
        direction LR
        Q["User Question"] --> Mem["5-Turn Sliding Window<br/>MemoryStore"]
        Mem --> Rewrite["Query Rewriter<br/>(LCEL + Few-shot)"]
        Q --> Rewrite
        Rewrite --> Hybrid["HybridRetriever<br/>(Chroma MMR + Relevance Gate<br/>+ BM25Plus + RRF + Rerank)"]
        Chroma --> Hybrid
        BM25File --> Hybrid
        Hybrid --> Prompt["QA Prompt<br/>(&lt;context&gt; + History)"]
        Prompt --> LLM["Chat LLM<br/>(API / Local, Streaming)"]
        LLM --> Out["Answer + Citations<br/>[file – trang X]"]
        Out --> ConvStore[("conversations.json")]
    end
```

### 4.2. Sơ đồ luồng xử lý một lượt hỏi–đáp (Sequence Diagram)

```mermaid
sequenceDiagram
    actor User
    participant UI as CLI / Streamlit UI
    participant Bot as RAGChatbot
    participant Mem as MemoryStore
    participant Ret as HybridRetriever
    participant LLM as Chat LLM

    User->>UI: Nhập câu hỏi (session_id)
    UI->>Bot: stream(question, session_id)
    Bot->>Mem: get_trimmed_messages(session_id)
    Mem-->>Bot: Tối đa 5 lượt gần nhất (<= 2000 tokens)
    opt Có lịch sử hội thoại
        Bot->>LLM: _rewrite_chain(history_text, question)
        LLM-->>Bot: standalone_question
    end
    Bot->>Ret: invoke(standalone_question)
    Ret->>Ret: Semantic search + min_relevance_score gate
    alt Bị chặn bởi Relevance Gate hoặc không có kết quả
        Ret-->>Bot: []
        Bot-->>UI: StreamEvent(NOT_FOUND_MESSAGE, citations=[])
    else Có tài liệu phù hợp
        Ret->>Ret: BM25Plus search + RRF (+ optional CrossEncoder rerank)
        Ret-->>Bot: Top-K Documents
        Bot->>LLM: _qa_chain.stream(context, chat_history, standalone_question)
        loop Streaming tokens
            LLM-->>Bot: token
            Bot-->>UI: StreamEvent(type="token")
        end
        Bot->>Mem: add_turn(question, answer)
        Bot-->>UI: StreamEvent(type="done", response=RAGResponse)
    end
    UI-->>User: Hiển thị câu trả lời + Nguồn trích dẫn
```

### 4.3. Cấu trúc thư mục & Trách nhiệm các module

| Đường dẫn | Trách nhiệm chính |
|---|---|
| `src/rag/config.py` | Lớp `Settings` (pydantic-settings), đọc `.env`, validate ràng buộc cấu hình và API key. |
| `src/rag/providers.py` | Factory `get_llm()`, `get_embeddings()`, hàm `embedding_id()`, kiểm tra kết nối Ollama (`check_ollama_ready()`), `provider_summary()`. |
| `src/rag/ingestion.py` | Quét PDF, đọc bằng PyMuPDF, làm sạch văn bản (`clean_page_text`, `_strip_repeated_headers_footers`), chia chunk, ingest tăng dần (`ingest_pdfs`), lưu/đọc BM25 JSON. |
| `src/rag/vectorstore.py` | Quản lý thư mục collection Chroma theo `embedding_id`, đọc/ghi `manifest.json`, mở/xóa/reset collection, thống kê `get_store_stats()`. |
| `src/rag/retriever.py` | `tokenize_for_bm25()`, `BM25DocumentRetriever`, `reciprocal_rank_fusion()`, `HybridRetriever` (tích hợp Relevance Gate & Reranker), `build_retriever()`. |
| `src/rag/memory.py` | `SlidingWindowChatHistory` (cửa sổ trượt $N$ lượt + giới hạn token) và `MemoryStore` quản lý nhiều `session_id`. |
| `src/rag/prompts.py` | Các prompt template: `build_rewrite_prompt()` (few-shot) và `build_qa_prompt()` (chống prompt injection, bám sát `<context>`). |
| `src/rag/chain.py` | Lớp `RAGChatbot` xây bằng LCEL, nhận diện ngôn ngữ, `ask()` đồng bộ, `stream()` bất đồng bộ từng token, `RAGResponse`, `StreamEvent`. |
| `src/rag/citations.py` | `Citation`, `extract_citations()`, `format_context()`, `format_citations_markdown()`, `format_citations_text()`. |
| `src/rag/conversations.py` | `Conversation` và `ConversationStore` lưu trữ đa hội thoại dạng JSON bền vững và đồng bộ `MemoryStore`. |
| `src/rag/utils.py` | Cấu hình logging kèm `_SecretRedactingFilter`, `sha256_file()`, `normalize_nfc()`, `strip_accents()`, `slugify()`. |
| `app/cli.py` | Ứng dụng CLI Typer (`status`, `ingest`, `ask`, `chat`). |
| `app/streamlit_app.py` | Ứng dụng Web UI Streamlit hỗ trợ streaming, quản lý hội thoại, chuyển mode, upload & index PDF. |
| `eval/questions.jsonl` & `eval/run_eval.py` | Bộ dữ liệu câu hỏi chuẩn (22 câu) và script đánh giá sinh báo cáo `eval/report.md`. |
| `tests/` | 4 bộ test tự động (`test_providers.py`, `test_ingestion.py`, `test_chain.py`, `test_conversations.py`) và fixture `sample.pdf`. |

---

## 5. Đặc tả thiết kế dữ liệu & Thuật toán cốt lõi

### 5.1. Cấu trúc lưu trữ trên đĩa
```text
data/
├── conversations.json                         # Lịch sử đa hội thoại (Web UI)
└── vectorstore/
    └── <embedding_id>/                        # VD: local_ollama_bge-m3
        ├── chroma/                            # Dữ liệu SQLite & HNSW của ChromaDB
        ├── manifest.json                      # SHA-256, số trang, số chunk theo rel_path
        └── bm25_docs.json                     # Danh sách toàn bộ chunk (page_content + metadata)
```

### 5.2. Schema dữ liệu chính

**1. Metadata của mỗi Document Chunk (Chroma & BM25):**
```json
{
  "source": "WAFFLED - Exploiting Parsing Discrepancies.pdf",
  "rel_path": "WAF/WAFFLED - Exploiting Parsing Discrepancies.pdf",
  "topic": "WAF",
  "page": 3,
  "chunk_id": "WAF/WAFFLED - Exploiting Parsing Discrepancies.pdf#p3_c0"
}
```

**2. Schema `manifest.json`:**
```json
{
  "WAF/WAFFLED - Exploiting Parsing Discrepancies.pdf": {
    "sha256": "<64-hex-chars>",
    "pages": 14,
    "chunks": 42
  }
}
```

**3. Schema `data/conversations.json`:**
```json
{
  "version": 1,
  "conversations": [
    {
      "id": "a1b2c3d4e5f6",
      "title": "WAFFLED khai thác lỗ hổng gì?",
      "created_at": "2026-12-10T00:00:00+00:00",
      "updated_at": "2026-12-10T00:01:00+00:00",
      "messages": [
        { "role": "user", "content": "WAFFLED khai thác lỗ hổng gì?" },
        {
          "role": "assistant",
          "content": "...",
          "citations": [
            { "source": "WAFFLED.pdf", "page": 1, "snippet": "..." }
          ]
        }
      ]
    }
  ]
}
```

### 5.3. Thuật toán cốt lõi

1. **Tokenize tiếng Việt cho BM25 (`tokenize_for_bm25`)**:
   - Chuẩn hóa NFC + chuyển chữ thường + tách token theo regex `[0-9A-Za-zÀ-ỹ_]+`.
   - Với mỗi token có dấu, sinh thêm biến thể không dấu (kể cả `đ` → `d`) đưa vào danh sách token.
   - Chấm điểm bằng `BM25Plus(tokenized, delta=0.0)` để tránh lỗi `IDF = 0` khi tập tài liệu nhỏ.

2. **Weighted Reciprocal Rank Fusion (RRF)**:
   Với tập danh sách xếp hạng từ Semantic ($L_s$, trọng số $w_s$) và BM25 ($L_k$, trọng số $w_k$), điểm hợp nhất của tài liệu $d$ được tính bởi:
   $$\text{RRF}(d) = \sum_{i \in \{s, k\}} \frac{w_i}{60 + \text{rank}_i(d)}$$
   Các tài liệu được khử trùng lặp theo `chunk_id` và sắp xếp giảm dần theo $\text{RRF}(d)$.

3. **Relevance Gate (Tối ưu 1 lần embed)**:
   - Câu hỏi được nhúng thành vector `query_vec` duy nhất 1 lần.
   - Kiểm tra độ liên quan cao nhất `top_score` bằng `similarity_search_by_vector_with_relevance_scores`.
   - Nếu `top_score < min_relevance_score`, dừng truy xuất và trả về rỗng. Nếu đạt, tái sử dụng `query_vec` để chạy `max_marginal_relevance_search_by_vector` (nếu `USE_MMR=true`).

---

## 6. Đặc tả cấu hình & Biến môi trường

### 6.1. Bảng tham số cấu hình (`Settings` / `.env`)

| Biến môi trường | Kiểu | Mặc định | Ràng buộc | Mô tả |
|---|---|---|---|---|
| `MODE` | `str` | `api` | `api \| local` | Chế độ hoạt động của hệ thống. |
| `API_PROVIDER` | `str` | `openai` *(trong `.env.example`: `google`)* | `google \| openai \| anthropic` | Nhà cung cấp API khi `MODE=api`. |
| `GOOGLE_API_KEY` / `GEMINI_API_KEY` | `SecretStr` | `None` | Bắt buộc khi `google` | API key Google Gemini. |
| `OPENAI_API_KEY` | `SecretStr` | `None` | Bắt buộc khi `openai` | API key OpenAI. |
| `ANTHROPIC_API_KEY` | `SecretStr` | `None` | Bắt buộc khi `anthropic` | API key Anthropic. |
| `API_LLM_MODEL` | `str` | Tự động theo provider | — | Tên model chat ở API mode. |
| `API_EMBEDDING_MODEL` | `str` | Tự động theo provider | — | Tên model embedding ở API mode. |
| `LOCAL_BACKEND` | `str` | `ollama` | `ollama \| huggingface` | Backend cục bộ khi `MODE=local`. |
| `OLLAMA_BASE_URL` | `str` | `http://localhost:11434` | URL hợp lệ | Địa chỉ máy chủ Ollama. |
| `LOCAL_LLM_MODEL` | `str` | `qwen2.5:7b` | — | Tên model chat cục bộ. |
| `LOCAL_EMBEDDING_MODEL` | `str` | `bge-m3` | — | Tên model embedding cục bộ (nếu chứa `/` sẽ ưu tiên `HuggingFaceEmbeddings`). |
| `CHUNK_SIZE` | `int` | `1000` | `100..10000` | Độ dài ký tự tối đa mỗi chunk. |
| `CHUNK_OVERLAP` | `int` | `150` | `0..5000`, `< CHUNK_SIZE` | Số ký tự chồng lấn giữa 2 chunk liền kề. |
| `TOP_K` | `int` | `5` | `1..50` | Số chunk cuối cùng đưa vào ngữ cảnh LLM. |
| `RETRIEVAL_MODE` | `str` | `hybrid` | `hybrid \| semantic \| keyword` | Chiến lược truy xuất. |
| `SEMANTIC_WEIGHT` | `float` | `0.6` | `0.0..1.0` | Trọng số tìm kiếm vector trong RRF. |
| `KEYWORD_WEIGHT` | `float` | `0.4` | `0.0..1.0`, tổng `> 0` | Trọng số tìm kiếm BM25 trong RRF. |
| `MIN_RELEVANCE_SCORE` | `float` | `0.35` | `0.0..1.0` | Ngưỡng chặn độ liên quan tối thiểu (`0` để tắt). |
| `USE_MMR` | `bool` | `true` | — | Bật Maximal Marginal Relevance cho đa dạng hóa chunk. |
| `USE_RERANK` | `bool` | `false` | — | Bật Cross-Encoder reranking. |
| `RERANK_MODEL` | `str` | `BAAI/bge-reranker-v2-m3` | — | Model Cross-Encoder dùng khi `USE_RERANK=true`. |
| `TEMPERATURE` | `float` | `0.1` *(trong `.env.example`: `0.15`)* | `0.0..2.0` | Độ sáng tạo của LLM (thấp để bám sát tài liệu). |
| `REPEAT_PENALTY` | `float` | `1.12` | `1.0..2.0` | Hệ số phạt lặp từ cho Ollama (`repeat_last_n=128`). |
| `MAX_OUTPUT_TOKENS` | `int` | `1024` | `64..8192` | Giới hạn token đầu ra tối đa. |
| `MAX_HISTORY_TURNS` | `int` | `5` | `1..50` | Số lượt hỏi–đáp lưu trong cửa sổ trượt. |
| `MAX_HISTORY_TOKENS` | `int` | `2000` | `200..32000` | Ngân sách token tối đa cho lịch sử hội thoại. |
| `EMBEDDING_BATCH_SIZE` | `int` | `64` | `1..1024` | Kích thước lô khi tạo embedding. |
| `MAX_UPLOAD_MB` | `int` | `50` | `1..500` | Dung lượng tối đa mỗi file PDF upload trên Web UI. |
| `REQUEST_TIMEOUT` | `int` | `60` | `5..600` | Thời gian chờ tối đa (giây) cho lời gọi API. |
| `MAX_RETRIES` | `int` | `3` | `0..10` | Số lần thử lại khi gặp lỗi mạng/rate limit. |
| `PDF_DIR` | `Path` | `PDF-20261205T141443Z-1-001/PDF` | — | Thư mục nguồn chứa tài liệu PDF. |
| `VECTORSTORE_DIR` | `Path` | `data/vectorstore` | — | Thư mục lưu Chroma, manifest và BM25. |
| `CONVERSATIONS_FILE` | `Path` | `data/conversations.json` | — | File JSON lưu lịch sử đa hội thoại. |
| `LOG_LEVEL` | `str` | `INFO` | — | Mức log (`DEBUG`, `INFO`, `WARNING`, `ERROR`). |

### 6.2. Bảng Provider & Model mặc định

| Mode | Provider / Backend | LLM mặc định | Embedding mặc định |
|---|---|---|---|
| `api` | `google` | `gemini-3.5-flash-lite` | `models/gemini-embedding-001` |
| `api` | `openai` | `gpt-4o-mini` | `text-embedding-3-small` |
| `api` | `anthropic` | `claude-3-5-haiku-latest` | Fallback sang OpenAI (`text-embedding-3-small`) hoặc Google (`models/text-embedding-004`) |
| `local` | `ollama` | `qwen2.5:7b` | `bge-m3` |
| `local` | `huggingface` | Cấu hình qua `LOCAL_LLM_MODEL` | Cấu hình qua `LOCAL_EMBEDDING_MODEL` |

---

## 7. Đặc tả kiểm thử & Đánh giá

### 7.1. Kiểm thử tự động (`pytest`)
Toàn bộ 22 test case chạy hoàn toàn offline (dùng `FakeListChatModel` / `FakeEmbeddings`, không cần API key hay internet):
- `tests/test_providers.py` (8 test): kiểm tra validate API key (OpenAI/Google), validate `chunk_overlap`, chuyển đổi API/Local LLM & Embeddings không sửa code, định danh `embedding_id` tương thích Chroma, thông báo lỗi thân thiện khi Ollama tắt, mặc định Gemini và alias `GEMINI_API_KEY`.
- `tests/test_ingestion.py` (5 test): kiểm tra chuẩn hóa tiếng Việt NFC & nối gạch nối, tokenize BM25 bỏ dấu tăng recall, ingest tăng dần idempotent & bỏ qua file lỗi, tìm kiếm hybrid/lọc nguồn/tốc độ, báo lỗi khi mở collection chưa tồn tại.
- `tests/test_chain.py` (5 test): kiểm tra cửa sổ trượt 7 lượt chỉ giữ 5 lượt cuối, cô lập session & `clear()`, khử trùng lặp trích dẫn & giới hạn snippet, integration test 7 lượt đầy đủ với trích dẫn, từ chối câu hỏi ngoài phạm vi & streaming.
- `tests/test_conversations.py` (4 test): kiểm tra CRUD cuộc trò chuyện, tự đặt tiêu đề & xóa tin nhắn, đồng bộ `sync_memory()`, khôi phục an toàn khi file JSON bị hỏng.

### 7.2. Tiêu chí nghiệm thu & Kết quả đánh giá thực tế
Tiêu chí mục tiêu (theo `PLAN.md`):
- **Hit Rate@5**: $\ge 80\%$
- **Refusal Rate** (từ chối đúng câu ngoài tài liệu): $\ge 90\%$
- **5-Turn Memory**: Giữ chính xác tối đa 5 lượt sau chuỗi 7 lượt liên tiếp.

Kết quả đo thực tế gần nhất (`eval/report.md`, trên 22 câu hỏi `eval/questions.jsonl`):

| Mode | LLM | Embedding | Hit@K Semantic | Hit@K Keyword | Hit@K Hybrid | Correctness | Refusal Rate | Retrieval (ms) | E2E (s) | 5-Turn Memory |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|:---:|
| `local` | `qwen2.5:3b` | `bge-m3` | 93.8% | 81.2% | 93.8% | 93.8% | 100.0% | 79.3 | 1.46 | ✅ |

---

## 8. Giới hạn hiện tại & Hướng phát triển

### 8.1. Giới hạn hiện tại
- **PDF dạng scan / ảnh**: Hệ thống chỉ cảnh báo trang có $< 20$ ký tự text, chưa tích hợp OCR tự động.
- **Bảng biểu phức tạp**: Trích xuất text thuần từ PyMuPDF có thể làm mất cấu trúc cột/hàng của các bảng nhiều lớp.
- **Môi trường đa người dùng**: `conversations.json` và `MemoryStore` được thiết kế cho sử dụng cục bộ đơn người dùng (single-tenant), chưa có cơ chế khóa đồng thời phân tán hoặc xác thực người dùng.

### 8.2. Hướng phát triển (v2.0+)
- Tích hợp OCR tùy chọn (`pytesseract` / PaddleOCR) cho trang scan và bộ phân tích bố cục bảng (`pdfplumber` / `unstructured` / Docling).
- Đóng gói triển khai bằng `Dockerfile` và `docker-compose.yml` (kèm container Ollama).
- Bổ sung lớp API REST (`FastAPI`) và cơ sở dữ liệu quan hệ (SQLite/PostgreSQL) cho lưu trữ hội thoại đa người dùng.
- Tích hợp thêm bộ đánh giá ngữ nghĩa sâu (RAGAS / LLM-as-a-Judge) vào `eval/run_eval.py`.
