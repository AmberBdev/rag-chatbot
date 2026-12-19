# Nâng cấp rag-chatbot: từ Naive RAG (Qdrant + BM25) sang Knowledge Graph RAG (LightRAG)

Tài liệu này mô tả từng bước thay phần truy xuất của `rag-chatbot` bằng knowledge graph đã build sẵn
trong `/home/hoangtung386/Projects/Build-knowledge-graph`, và chi tiết cần sửa ở từng file.

> Trạng thái: **đã thực hiện** trên nhánh `feat/lightrag-kg`. Mục 5 ở cuối ghi lại các quyết định
> đã chốt và những điểm khác so với bản kế hoạch ban đầu. Hướng dẫn sử dụng hiện hành nằm trong `README.md`.

---

## 0. Hiện trạng (đã kiểm tra trên máy)

### rag-chatbot (Naive RAG)

| Thành phần | Vị trí | Kích thước |
|---|---|---|
| Qdrant server (Docker, container `rag-chatbot-qdrant`, đang chạy) | `data/qdrant_storage/` | 201 MB |
| Qdrant embedded (cho test) | `data/qdrant/` | 12 KB |
| Manifest + cache BM25 | `data/state/openrouter_openai_text-embedding-3-small_d1536/` | 24 MB |
| Tài liệu nguồn (Markdown OCR, `## Trang N` / `## Page N`) | `data/*.md` | 41 file |
| Lịch sử hội thoại | `data/conversations.json` | 32 KB |

Luồng hiện tại: câu hỏi → rewrite theo 5 lượt chat → Qdrant (MMR) + BM25 → RRF → (rerank) → prompt → LLM.

### Build-knowledge-graph (LightRAG 1.5.7, bản fork)

Output đã build xong ở `rag_storage_duoc_ly/` (~1,8 GB), tất cả 40/40 tài liệu ở trạng thái `processed`:

| File | Nội dung | Kích thước |
|---|---|---|
| `graph_chunk_entity_relation.graphml` | Đồ thị: 42.120 node, 103.386 cạnh | 100 MB |
| `vdb_entities.json` / `vdb_relationships.json` / `vdb_chunks.json` | Vector (NanoVectorDB, 1024 chiều) | 342 / 819 / 59 MB |
| `kv_store_text_chunks.json` | 5.460 chunk (nội dung gốc, `file_path`, `full_doc_id`) | 21 MB |
| `kv_store_full_docs.json` | Nội dung đầy đủ 40 tài liệu | 18 MB |
| `kv_store_entity_chunks.json`, `kv_store_relation_chunks.json`, `kv_store_full_entities.json`, `kv_store_full_relations.json` | Chỉ mục entity/relation → chunk | 15 / 30 / 2 / 9 MB |
| `kv_store_llm_response_cache.json` | Cache LLM lúc extract | 392 MB |
| `kv_store_doc_status.json` | Trạng thái tài liệu | 0,4 MB |
| `scan_spool/` | Thư mục tạm của lệnh scan | không cần |

Cấu hình đã dùng để build (phải dùng **đúng** cấu hình này khi truy vấn, nếu không vector sẽ không khớp):

- Embedding: `perplexity/pplx-embed-v2-context-0.6b` qua OpenRouter, `EMBEDDING_DIM=1024`,
  bất đối xứng qua trường `input_type` (`query` khi truy vấn, `document` khi index).
- LLM extract: `meta/muse-ember-1.1` (chỉ cần lại nếu nạp thêm tài liệu).
- Storage mặc định: `JsonKVStorage`, `NanoVectorDBStorage`, `NetworkXStorage`, `JsonDocStatusStorage`, workspace rỗng.

### Những điều đã xác minh, ảnh hưởng tới thiết kế

1. **Hai bộ tài liệu giống hệt nhau.** 40 file trong KG trùng byte-by-byte với `rag-chatbot/data/`.
   `data/` của chatbot thừa 1 file trùng: `IDSA_Nhiễm trùng đường tiểu 1 (1).md` (KG đã loại).
2. **Chunk trong KG không có số trang.** 0/5.460 chunk có `start_page`/`end_page`, vì code của fork
   chỉ tính số trang cho PDF, còn corpus là `.md`.
3. **Có thể bổ sung số trang mà không cần build lại.** Cả 5.460 chunk đều nằm nguyên văn trong
   `kv_store_full_docs.json`, nên tìm được vị trí ký tự của chunk rồi suy ra trang từ heading
   `## Trang N` / `## Page N` đứng trước nó. 4.839 chunk bắt đầu ngay bằng heading trang.
4. **RAM là ràng buộc lớn nhất.** Máy có 7 GB RAM, lúc kiểm tra còn trống ~2 GB. LightRAG nạp toàn bộ
   file JSON/vector vào RAM khi khởi động (`lightrag-server` từng chạy được trên máy này).
   Vì vậy **không chạy song song** `lightrag-server` và `rag-serve` trên cùng bộ dữ liệu.
5. **LightRAG gắn storage vào một event loop.** `initialize_storages()` ghi lại `_owning_loop`;
   gọi từ loop khác sẽ lỗi. Backend FastAPI của chatbot chạy endpoint đồng bộ trong threadpool, nên
   cần một **thread riêng giữ event loop cố định** cho LightRAG.

---

## 1. Kiến trúc đích

```text
Câu hỏi ──► (Rewrite theo 5 lượt chat — giữ nguyên)
        ──► KGRetriever ──► LightRAG.aquery_data(mode=mix)    [chỉ truy xuất, KHÔNG sinh câu trả lời]
                              ├─ keywords (LLM) high/low level
                              ├─ entities  (vdb_entities  + graph)
                              ├─ relations (vdb_relationships + graph)
                              └─ chunks    (vdb_chunks + chunk của entity/relation)
        ──► format_context: [Thực thể] + [Quan hệ] + [Đoạn tài liệu [n] [file, trang X]]
        ──► Prompt QA (giữ nguyên quy tắc grounded) ──► LLM OpenRouter (streaming SSE)
        ──► Citations: từ chunks + số trang (sidecar chunk_pages.json) ──► popup preview .md
```

Lý do chọn cách này:

- **Dùng LightRAG như thư viện, không qua `lightrag-server`.** Chatbot tự mở thư mục KG đã copy sang,
  nên dự án tự chứa và chỉ tốn RAM một lần. Gọi HTTP tới `lightrag-server` cũng được, nhưng phải chạy hai
  server và dữ liệu vẫn nằm bên dự án kia (trái với yêu cầu chuyển output sang đây).
- **Chỉ dùng `aquery_data` (truy xuất), giữ phần sinh câu trả lời của chatbot.** Nhờ vậy giữ được bộ nhớ
  5 lượt, rewrite câu hỏi, prompt chống bịa, streaming SSE, trích dẫn có số trang và popup preview.
  `aquery` của LightRAG cũng sinh được câu trả lời, nhưng sẽ mất các tính năng đó.
- **Số trang nằm ở file sidecar** (`chunk_pages.json`), không sửa file storage của LightRAG. Storage giữ
  nguyên định dạng gốc, có thể mở lại bằng `lightrag-server` bất cứ lúc nào.

---

## 2. Các bước thực hiện

### Bước 1 — Dừng Qdrant và xoá vector database cũ

```bash
cd /home/hoangtung386/Projects/rag-chatbot
docker compose down                       # dừng + xoá container rag-chatbot-qdrant (đang chạy)
rm -rf data/qdrant_storage data/qdrant data/state
docker image rm qdrant/qdrant:latest      # tuỳ chọn, giải phóng dung lượng image
```

- Cả ba thư mục thuộc user `hoangtung386`, không cần `sudo`.
- `data/` nằm trong `.gitignore`, nên **xoá là mất hẳn**. Nếu muốn giữ đường lui, chạy trước:
  `tar czf ~/rag-chatbot-qdrant-backup.tgz data/qdrant_storage data/state` (~200 MB).
- **Giữ lại**: `data/*.md` (nguồn cho popup preview) và `data/conversations.json`.
- Chuyển file trùng ra khỏi corpus: `mkdir -p data/_excluded && mv "data/IDSA_Nhiễm trùng đường tiểu 1 (1).md" data/_excluded/`.

### Bước 2 — Copy output knowledge graph sang chatbot

```bash
mkdir -p data/kg_storage
rsync -a --info=progress2 --exclude scan_spool \
  /home/hoangtung386/Projects/Build-knowledge-graph/rag_storage_duoc_ly/ data/kg_storage/
# Prompt entity-type: chỉ cần khi nạp thêm tài liệu vào KG sau này
mkdir -p kg_prompts && cp -a /home/hoangtung386/Projects/Build-knowledge-graph/prompts/. kg_prompts/
```

- Dùng copy thay vì move: bản gốc bên Build-knowledge-graph giữ làm backup (đĩa còn 67 GB trống).
- Kiểm tra: `ls data/kg_storage` phải đủ 12 file JSON/GraphML; `du -sh data/kg_storage` ≈ 1,8 GB.
- Chỉ chạy `rag-serve` sau khi đã tắt `lightrag-server` (ràng buộc RAM ở mục 0).

### Bước 3 — Cài LightRAG vào môi trường của chatbot

Sửa `pyproject.toml`:

```toml
dependencies = [
    "langchain-core>=1.0.0,<2.0.0",
    "langchain-openai>=1.0.0,<2.0.0",      # LLM trả lời (giữ)
    "lightrag-hku",                        # Knowledge-graph retrieval
    "pydantic>=2.10.0,<3.0.0",
    "pydantic-settings>=2.10.0,<3.0.0",
    "python-dotenv>=1.0.0,<2.0.0",
    "tenacity>=9.0.0,<10.0.0",
    "typer>=0.15.0,<1.0.0",
    "fastapi>=0.115.0,<1.0.0",
    "uvicorn[standard]>=0.30.0,<1.0.0",
    "python-multipart>=0.0.9,<1.0.0",
]

[tool.uv.sources]
# Dùng đúng bản fork đã build KG (cùng phiên bản = cùng định dạng storage)
lightrag-hku = { path = "../Build-knowledge-graph", editable = true }
```

- **Bỏ**: `qdrant-client`, `rank-bm25`, `langchain-text-splitters`, `pymupdf` (corpus chỉ có `.md`),
  extra `rerank` (`sentence-transformers`). LightRAG có reranker riêng nếu cần sau này.
- Chạy `uv sync` rồi kiểm tra `uv run python -c "import lightrag; print(lightrag.__version__)"` → `1.5.7`.
- Cả hai dự án đều dùng Python 3.14, không xung đột.

### Bước 4 — Bổ sung số trang cho chunk (script chạy một lần)

File mới `scripts/build_chunk_pages.py`, xuất `data/kg_storage/chunk_pages.json`:

```python
"""Tính start_page/end_page cho mọi chunk của KG từ heading '## Trang N' / '## Page N'."""

import bisect, json, re, sys
from pathlib import Path

PAGE_RE = re.compile(r"^##\s+(?:Trang|Page)\s+(\d+)\s*$", re.IGNORECASE | re.MULTILINE)


def page_index(content: str) -> tuple[list[int], list[int]]:
    """(offset bắt đầu heading, số trang) theo thứ tự trong tài liệu."""
    offs, pages = [], []
    for m in PAGE_RE.finditer(content):
        offs.append(m.start())
        pages.append(int(m.group(1)))
    return offs, pages


def page_at(offs, pages, pos: int) -> int | None:
    i = bisect.bisect_right(offs, pos) - 1
    return pages[i] if i >= 0 else (pages[0] if pages else None)  # phần mở đầu -> trang đầu


def main(storage: Path) -> None:
    docs = json.loads((storage / "kv_store_full_docs.json").read_text("utf-8"))
    chunks = json.loads((storage / "kv_store_text_chunks.json").read_text("utf-8"))
    index = {doc_id: page_index(d.get("content", "")) for doc_id, d in docs.items()}
    result, missing = {}, 0
    # Duyệt theo (doc, chunk_order_index) để tìm vị trí tiến dần, xử lý đúng đoạn lặp lại.
    cursor: dict[str, int] = {}
    for cid, c in sorted(
        chunks.items(), key=lambda kv: (kv[1]["full_doc_id"], int(kv[1]["chunk_order_index"]))
    ):
        doc_id = c["full_doc_id"]
        content = docs[doc_id]["content"]
        start = content.find(
            c["content"], max(0, cursor.get(doc_id, 0) - 2000)
        )  # overlap ~100 token
        if start < 0:
            start = content.find(c["content"])
        if start < 0:
            missing += 1
            continue
        end = start + len(c["content"]) - 1
        cursor[doc_id] = start
        offs, pages = index[doc_id]
        result[cid] = {
            "start_page": page_at(offs, pages, start),
            "end_page": page_at(offs, pages, end),
        }
    (storage / "chunk_pages.json").write_text(json.dumps(result, ensure_ascii=False), "utf-8")
    print(f"{len(result)} chunk có số trang, {missing} không định vị được")


if __name__ == "__main__":
    main(Path(sys.argv[1] if len(sys.argv) > 1 else "data/kg_storage"))
```

- Kỳ vọng: `5460 chunk có số trang, 0 không định vị được`. Một chunk phủ nhiều trang được ghi `start_page`–`end_page`.
- Quy tắc đánh trang này cũng sửa luôn lỗi cũ: nhận cả `## Page N` (2 sách tiếng Anh), heading `##`
  giữa trang không còn làm nhảy số trang, phần tiêu đề `# Tên file` thuộc trang đầu.
- Khi KG nạp thêm tài liệu, chạy lại script này (mất vài giây).

### Bước 5 — Cấu hình (`src/rag/config.py`, `.env.example`)

**Xoá** các trường: `qdrant_url`, `qdrant_api_key`, `qdrant_path`, `chunk_size`, `chunk_overlap`,
`chunking_strategy`, `semantic_*`, `retrieval_mode` (cũ), `semantic_weight`, `keyword_weight`,
`min_relevance_score`, `use_mmr`, `use_rerank`, `rerank_model`, `embedding_batch_size`,
`embedding_workers`, `embedding_dimensions`, `state_dir`, cùng các property `qdrant_*`.

**Thêm**:

```python
# --- Knowledge graph (LightRAG) ---
kg_working_dir: Path = Path("data/kg_storage")
kg_workspace: str = ""
# PHẢI trùng cấu hình lúc build KG (Build-knowledge-graph/.env)
kg_embedding_model: str = "perplexity/pplx-embed-v2-context-0.6b"
kg_embedding_dim: int = Field(default=1024, ge=32, le=8192)
kg_embedding_max_tokens: int = 8192
kg_query_input_type: str = "query"
kg_document_input_type: str = "document"
# LLM dùng cho bước trích keyword của LightRAG (rẻ + nhanh); mặc định = LLM trả lời
kg_keyword_llm_model: str | None = None
# Truy xuất
kg_query_mode: Literal["mix", "local", "global", "hybrid", "naive"] = "mix"
kg_top_k: int = Field(default=40, ge=1, le=200)  # số entity/relation
kg_chunk_top_k: int = Field(default=10, ge=1, le=100)  # số chunk đưa vào ngữ cảnh
kg_max_entity_tokens: int = 6000
kg_max_relation_tokens: int = 8000
kg_max_total_tokens: int = 30000
kg_cosine_threshold: float = Field(default=0.2, ge=0.0, le=1.0)
kg_enable_llm_cache: bool = True  # cache keyword theo câu hỏi trong kv_store_llm_response_cache
```

- `openrouter_embedding_model` không còn dùng để truy xuất. Chatbot chỉ còn **một** embedding model là
  `kg_embedding_model`, nên ô "Embedding model" trên frontend sẽ bỏ (đổi model = phải build lại KG).
- `pdf_dir` đổi tên thành `docs_dir` (mặc định `data`) vì chỉ còn dùng cho preview; giữ alias `PDF_DIR` để `.env` cũ vẫn chạy.
- `top_k` của frontend ánh xạ sang `kg_chunk_top_k`; `retrieval_mode` ánh xạ sang `kg_query_mode`
  (`mix` | `local` | `global` | `hybrid` | `naive`).

### Bước 6 — Sửa code chi tiết theo từng file

#### 6.1 Xoá

| File | Lý do |
|---|---|
| `src/rag/qdrant_store.py` | Qdrant bị loại |
| `src/rag/retriever.py` | BM25 + RRF + MMR + cross-encoder bị thay bởi LightRAG |
| `src/rag/chunking.py` | Chunking do LightRAG làm lúc build |
| `src/rag/ingestion.py` | Ingest do Build-knowledge-graph làm (xem câu hỏi Q2) |
| `docker-compose.yml` | Chỉ chứa service Qdrant |
| `tests/test_qdrant_local.py`, `tests/test_chunking.py`, `tests/test_ingestion.py` | Test cho code đã xoá |

#### 6.2 Mới: `src/rag/kg_engine.py` — vòng đời LightRAG trong một event loop riêng

```python
"""LightRAG engine: mở KG đã build, chạy trên một event loop cố định ở thread nền."""

from __future__ import annotations
import asyncio, json, logging, threading
from concurrent.futures import Future
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from lightrag import LightRAG, QueryParam
from lightrag.llm.openrouter import openrouter_complete, openrouter_embed
from lightrag.utils import EmbeddingFunc

from rag.config import Settings

logger = logging.getLogger("rag.kg_engine")


class KGNotReadyError(RuntimeError):
    """Thư mục KG thiếu hoặc rỗng."""


_REQUIRED_FILES = (
    "kv_store_text_chunks.json",
    "vdb_chunks.json",
    "vdb_entities.json",
    "vdb_relationships.json",
    "graph_chunk_entity_relation.graphml",
)


class KGEngine:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self._loop = asyncio.new_event_loop()
        self._thread = threading.Thread(
            target=self._loop.run_forever, name="lightrag-loop", daemon=True
        )
        self._thread.start()
        self.rag: LightRAG | None = None
        self.chunk_pages: dict[str, dict[str, int]] = {}

    # -- chạy coroutine trên loop của LightRAG từ code đồng bộ (FastAPI threadpool, CLI)
    def run(self, coro, timeout: float | None = None) -> Any:
        fut: Future = asyncio.run_coroutine_threadsafe(coro, self._loop)
        return fut.result(timeout=timeout or self.settings.request_timeout * 3)

    def start(self) -> None:
        wd = Path(self.settings.kg_working_dir)
        missing = [f for f in _REQUIRED_FILES if not (wd / f).exists()]
        if missing:
            raise KGNotReadyError(f"Thiếu file KG trong {wd}: {', '.join(missing)}")
        self.rag = self.run(self._create(), timeout=600)  # nạp ~1,8 GB JSON lần đầu: chậm
        pages_file = wd / "chunk_pages.json"
        if pages_file.exists():
            self.chunk_pages = json.loads(pages_file.read_text("utf-8"))
        else:
            logger.warning("Chưa có %s — trích dẫn sẽ không có số trang.", pages_file)

    async def _create(self) -> LightRAG:
        s = self.settings
        key = s.openrouter_key

        async def embed(texts: list[str], context: str = "document", **_: Any):
            return await openrouter_embed(
                texts,
                model=s.kg_embedding_model,
                base_url=s.openrouter_base_url,
                api_key=key,
                embedding_dim=s.kg_embedding_dim,
                context=context,
                input_type=s.kg_query_input_type
                if context == "query"
                else s.kg_document_input_type,
            )

        async def llm(prompt, system_prompt=None, history_messages=None, **kw):
            return await openrouter_complete(
                prompt,
                model=s.kg_keyword_llm_model or s.openrouter_llm_model,
                system_prompt=system_prompt,
                history_messages=history_messages or [],
                base_url=s.openrouter_base_url,
                api_key=key,
                **kw,
            )

        rag = LightRAG(
            working_dir=str(s.kg_working_dir),
            workspace=s.kg_workspace,
            embedding_func=EmbeddingFunc(
                embedding_dim=s.kg_embedding_dim,
                max_token_size=s.kg_embedding_max_tokens,
                func=embed,
                model_name=s.kg_embedding_model,
                supports_asymmetric=True,
            ),
            llm_model_func=llm,
            llm_model_name=s.kg_keyword_llm_model or s.openrouter_llm_model,
            enable_llm_cache=s.kg_enable_llm_cache,
            vector_db_storage_cls_kwargs={"cosine_better_than_threshold": s.kg_cosine_threshold},
        )
        await rag.initialize_storages()
        return rag

    # -- API đồng bộ cho chatbot
    def query_data(self, query: str, *, mode: str, chunk_top_k: int) -> dict[str, Any]:
        s = self.settings
        param = QueryParam(
            mode=mode,
            top_k=s.kg_top_k,
            chunk_top_k=chunk_top_k,
            max_entity_tokens=s.kg_max_entity_tokens,
            max_relation_tokens=s.kg_max_relation_tokens,
            max_total_tokens=s.kg_max_total_tokens,
            enable_rerank=False,
            include_references=True,
        )
        return self.run(self.rag.aquery_data(query, param))

    def get_chunk(self, chunk_id: str) -> dict[str, Any] | None:
        return self.run(self.rag.text_chunks.get_by_id(chunk_id))

    def stats(self) -> dict[str, Any]: ...  # số doc/chunk/node/edge, file list từ doc_status

    def close(self) -> None:
        if self.rag is not None:
            self.run(self.rag.finalize_storages(), timeout=120)
        self._loop.call_soon_threadsafe(self._loop.stop)
```

Ghi chú khi viết code thật:

- Tên tham số (`supports_asymmetric`, `context`, `llm_model_name`, `vector_db_storage_cls_kwargs`) đã đối chiếu với
  `lightrag/lightrag.py`, `lightrag/llm/openrouter.py` và `create_optimized_embedding_function` trong
  `lightrag/api/lightrag_server.py` của fork. Lúc implement sẽ chạy thử để chắc chắn vector query trùng
  không gian với lúc build (so cosine giữa chunk và câu hỏi mẫu).
- LightRAG kiểm tra danh tính embedding (`model_name`, `embedding_dim`) với dữ liệu đã lưu; sai tên model sẽ báo lỗi
  ngay lúc khởi động. Đó là hành vi mong muốn.
- **Chế độ chỉ đọc**: chatbot không gọi `ainsert`/`adelete`, nên không ghi gì vào storage ngoài cache keyword
  (`kv_store_llm_response_cache.json`, ghi khi `finalize_storages`). Đặt `kg_enable_llm_cache=false` nếu muốn storage bất biến.

#### 6.3 Mới: `src/rag/kg_retriever.py` — chuyển kết quả LightRAG thành ngữ cảnh + citation

```python
@dataclass
class KGContext:
    entities: list[dict[str, Any]]
    relations: list[dict[str, Any]]
    chunks: list[Document]  # metadata: source, rel_path, page, end_page, chunk_id
    keywords: dict[str, list[str]]

    @property
    def is_empty(self) -> bool:
        return not (self.chunks or self.entities or self.relations)


class KGRetriever:
    def __init__(
        self, engine: KGEngine, *, mode: str, chunk_top_k: int, source_filter: str | None = None
    ): ...

    def retrieve(self, query: str) -> KGContext:
        result = self.engine.query_data(query, mode=self.mode, chunk_top_k=self.chunk_top_k)
        if result.get("status") != "success":
            return KGContext([], [], [], {})  # -> chatbot trả "không tìm thấy"
        data = result["data"]
        chunks = []
        for c in data.get("chunks", []):
            fp = str(c.get("file_path", ""))
            if self.source_filter and fp != self.source_filter:
                continue
            pages = self.engine.chunk_pages.get(c.get("chunk_id", ""), {})
            chunks.append(
                Document(
                    page_content=c["content"],
                    metadata={
                        "source": Path(fp).name,
                        "rel_path": fp,
                        "chunk_id": c.get("chunk_id", ""),
                        "page": pages.get("start_page") or 1,
                        "end_page": pages.get("end_page"),
                    },
                )
            )
        return KGContext(
            data.get("entities", []),
            data.get("relationships", []),
            chunks,
            result.get("metadata", {}).get("keywords", {}),
        )
```

- `source_filter`: LightRAG không hỗ trợ lọc theo file khi truy vấn. Phương án đơn giản là lọc chunk sau khi
  truy xuất, chấp nhận có lúc ít chunk hơn (xem câu hỏi Q4).

#### 6.4 Sửa `src/rag/citations.py`

- `format_context(ctx: KGContext)` trả về ba khối, mỗi khối có giới hạn độ dài:

```text
### Thực thể liên quan
- Vancomycin (Thuốc): <description>
...
### Quan hệ
- Vancomycin → MRSA: <description> (keywords)
...
### Đoạn tài liệu
[1] [Dược thư quốc gia Việt Nam.md, trang 1532]
<content>
---
[2] ...
```

- `extract_citations(chunks)` giữ cách dedupe theo `(rel_path, page)`. `Citation` thêm `end_page: int | None`.
  CLI và frontend hiển thị `trang 12–13` khi chunk phủ nhiều trang.

#### 6.5 Sửa `src/rag/prompts.py`

Thêm vào `QA_SYSTEM_PROMPT` vài quy tắc (giữ nguyên các quy tắc grounded và chống prompt injection hiện có):

- Ngữ cảnh gồm ba phần: thực thể, quan hệ (tóm tắt từ đồ thị tri thức) và đoạn tài liệu gốc.
- Ưu tiên **đoạn tài liệu gốc** khi trích số liệu, liều dùng, phác đồ. Thực thể và quan hệ dùng để
  nối ý giữa các tài liệu.
- Không tự nhắc tới "thực thể"/"đồ thị" trong câu trả lời.

Câu few-shot của prompt rewrite đang lấy ví dụ an ninh mạng (WAFFLED, Degreaser). Đổi sang ví dụ dược lý
(ví dụ "Vancomycin dùng cho vi khuẩn nào?" → "nó gây độc thận không" → "Vancomycin có gây độc thận không?").

#### 6.6 Sửa `src/rag/chain.py`

- `RAGChatbot.__init__(settings, *, llm=None, retriever: KGRetriever | None = None, engine: KGEngine | None = None, ...)`.
- `ask()` / `stream()`: thay `docs = self.retriever.invoke(q)` bằng `ctx = self.retriever.retrieve(q)`;
  `if ctx.is_empty:` trả not-found như cũ; `context = format_context(ctx)`; `citations = extract_citations(ctx.chunks)`.
- Phần còn lại giữ nguyên: rewrite, retry, streaming, bộ nhớ 5 lượt, bỏ citation khi câu trả lời là "không tìm thấy".

#### 6.7 Sửa `src/rag/providers.py`

- Xoá `TruncatingEmbeddings`, `get_embeddings`, `embedding_id`. Embedding giờ nằm trong `kg_engine.py`.
- Giữ `get_llm()`. `provider_summary()` trả thêm `kg_embedding_model`, `kg_working_dir`, `kg_query_mode`.

#### 6.8 Sửa `src/rag/preview.py`

- Bỏ phụ thuộc `ingestion.py` (`load_pdf_documents`, `load_bm25_documents`) và bỏ nhánh PDF.
- `_resolve_cited_text`: lấy nội dung chunk bằng `engine.get_chunk(chunk_id)`, tra trực tiếp theo khoá trong RAM.
  Cách cũ mỗi lần bấm phải đọc lại file `bm25_docs.json` 24 MB.
- Chunk của LightRAG là **nguyên văn** markdown gốc, nên tô sáng đoạn trích sẽ khớp chính xác hơn trước
  (trước đây chunk đã bị làm sạch, nối dòng, nên thường chỉ khớp được phần đầu).
- `_md_page_segments`: dùng cùng quy tắc trang như Bước 4 (`Trang|Page`, heading `##` khác không tạo trang mới).

#### 6.9 Sửa backend

| File | Thay đổi |
|---|---|
| `backend/state.py` | `AppState` tạo **một** `KGEngine` lúc khởi động (lifespan) và đóng khi tắt. Cache bot theo cấu hình chỉ còn giữ `(llm, KGRetriever)`, KGRetriever rẻ vì dùng chung engine. Bỏ `get_embeddings`. `build_settings` bỏ override `openrouter_embedding_model`. |
| `backend/main.py` | Thêm `lifespan`: `state.engine.start()` lúc khởi động, `state.engine.close()` khi tắt. Nếu KG thiếu file: log lỗi rõ ràng và để `/api/status` báo `exists=false`, không để server sập. Chạy `uvicorn` với 1 worker (mỗi worker sẽ nạp riêng 1,8 GB). |
| `backend/schemas.py` | `ChatConfigIn`: bỏ `openrouter_embedding_model`, `use_rerank`. `retrieval_mode` nhận `mix/local/global/hybrid/naive`. `StatusOut` thay các trường Qdrant/BM25 bằng `kg_working_dir`, `doc_count`, `chunk_count`, `entity_count`, `relation_count`, `files`. `ConfigOut` thêm `kg_embedding_model`, bỏ `rerank_model`. `CitationOut` thêm `end_page`. |
| `backend/routers/meta.py` | `/api/status` đọc `engine.stats()` (đếm node/cạnh trên graph đã nạp, file từ `doc_status`), không cần API key. |
| `backend/routers/chat.py` | Map `KGNotReadyError` → 409. Phần còn lại giữ nguyên. |
| `backend/routers/documents.py` | Giữ `GET /preview`. Xoá `upload`, `ingest`, `ingest/stream` (chờ trả lời Q2). |
| `backend/cli.py` | Bỏ lệnh `ingest`. `status` in thống kê KG. `ask`/`chat` dùng `KGEngine`. Đổi `--retrieval` sang các mode của LightRAG. |

#### 6.10 Sửa frontend (`frontend/index.html`, `frontend/app.js`)

- Ô "Kiểu truy xuất": `mix` (mặc định), `local`, `global`, `hybrid`, `naive`, kèm tooltip giải thích ngắn.
- Bỏ ô Embedding model, toggle reranker, khối Upload/Index/Reset (chờ Q2).
- Khối trạng thái: số tài liệu, chunk, thực thể, quan hệ.
- Citation hiển thị `trang 12–13` khi có `end_page`.
- Tuỳ chọn: khối có thể gập "Thực thể & quan hệ đã dùng" dưới câu trả lời, cần backend trả thêm vài entity/relation trong sự kiện `done`.

### Bước 7 — Kiểm thử

- Test offline (không gọi mạng) với `FakeKGEngine` trả `aquery_data` giả lập:
  - `tests/test_kg_retriever.py`: map chunk → Document có số trang, `source_filter`, `status=failure` → rỗng.
  - `tests/test_chunk_pages.py`: script Bước 4 với tài liệu mẫu có `## Trang`, `## Page`, heading `##` giữa trang, chunk phủ hai trang.
  - Sửa `tests/test_chain.py`, `tests/test_api.py`, `tests/test_preview.py`, `tests/test_providers.py` theo API mới.
- Test tích hợp (tuỳ chọn, cần API key, đánh dấu `@pytest.mark.integration`): mở `data/kg_storage` thật,
  hỏi 3 câu trong `Question.md`, kiểm tra có chunk + citation có số trang.
- `uv run ruff check .` sạch (hiện đang có 20 lỗi cũ, sửa luôn).

### Bước 8 — Chạy và xác nhận

```bash
pkill -f lightrag-server || true            # tránh nạp KG hai lần (RAM)
uv run python scripts/build_chunk_pages.py  # một lần
uv run rag-serve                            # lần đầu nạp KG mất khoảng 30–90 giây
curl -s localhost:8000/api/status | jq      # doc_count=40, chunk_count=5460, entity≈42120, relation≈103386
uv run python -m backend.cli ask "Cơ chế kháng vancomycin của Enterococcus là gì?"
```

Tiêu chí đạt:
1. Server khởi động; RSS của tiến trình nằm trong khả năng RAM của máy (đo bằng `ps -o rss`).
2. Câu hỏi trong tài liệu có câu trả lời kèm nguồn `[file – trang X]` đúng trang. Kiểm tra bằng popup preview.
3. Câu hỏi ngoài tài liệu trả "Tôi không tìm thấy thông tin này trong tài liệu."
4. Hội thoại nhiều lượt vẫn nhớ 5 lượt và rewrite đúng.

### Bước 9 — Cập nhật tài liệu

- `README.md`: thay toàn bộ phần Qdrant/BM25/ingest bằng kiến trúc KG, các bước copy KG, chạy script số trang và `rag-serve`.
- `.env.example`: nhóm biến `KG_*` mới, bỏ nhóm Qdrant/chunking/rerank.
- `.gitignore`: `data/` đã được ignore (bao gồm `data/kg_storage`).

### Đường lui (rollback)

- Code: tất cả thay đổi nằm trên một nhánh git mới (đề xuất `feat/lightrag-kg`), nhánh cũ giữ nguyên.
- Dữ liệu: KG gốc vẫn ở `Build-knowledge-graph/rag_storage_duoc_ly`. Vector Qdrant cũ chỉ khôi phục được nếu đã tạo
  bản tar ở Bước 1; nếu không thì phải ingest lại từ `data/*.md` (tốn phí embedding).

---

## 3. Rủi ro đã biết

| Rủi ro | Ảnh hưởng | Cách giảm |
|---|---|---|
| RAM 7 GB, KG ~1,8 GB JSON nạp hết vào RAM | Server chậm hoặc bị OOM-kill | Chỉ chạy một tiến trình (không chạy song song `lightrag-server`, 1 worker uvicorn). Đo RSS ở Bước 8. Phương án dự phòng: chuyển vector sang Qdrant/PostgreSQL storage của LightRAG (cần re-embed). |
| Mode `mix` gọi LLM trích keyword trước mỗi câu hỏi | Thêm 1–3 giây và một ít phí mỗi câu | Dùng model nhanh cho `KG_KEYWORD_LLM_MODEL`, bật cache keyword |
| Sai cấu hình embedding so với lúc build | Truy xuất ra kết quả rác | Mặc định cấu hình khớp `.env` của Build-knowledge-graph; LightRAG tự kiểm tra `embedding_dim`; test tích hợp so cosine |
| Phụ thuộc path `../Build-knowledge-graph` | Clone chatbot sang máy khác sẽ thiếu thư viện | Xem câu hỏi Q1 |
| Không còn lọc theo tài liệu ở mức vector | Lọc theo file có thể trả ít chunk | Lọc sau truy xuất + tăng `chunk_top_k` khi có filter |

---

## 4. Câu hỏi cần bạn trả lời trước khi bắt đầu

- **Q1 — Cách cài LightRAG:** (a) path dependency trỏ vào `../Build-knowledge-graph` (đơn giản, đề xuất);
  (b) copy thư mục `lightrag/` của fork vào trong rag-chatbot (tự chứa nhưng nặng); (c) cài `lightrag-hku` từ PyPI
  (chỉ được nếu bản 1.5.7 có trên PyPI và tương thích storage).
- **Q2 — Nạp tài liệu mới:** chatbot có cần upload/ingest tài liệu mới vào KG không? Nếu có, mỗi tài liệu tốn
  phí LLM extract (`meta/muse-ember-1.1`) và thời gian dài, đồng thời code phải mở storage ở chế độ ghi. Đề xuất:
  giai đoạn này **bỏ** upload/ingest khỏi chatbot, vẫn build KG bằng Build-knowledge-graph rồi copy sang.
- **Q3 — Xoá dữ liệu:** có tạo bản tar backup Qdrant/BM25 (~225 MB) trước khi `rm -rf` không? Và copy KG
  (giữ bản gốc) hay move hẳn (tiết kiệm 1,8 GB)?
- **Q4 — Lọc theo tài liệu** (dropdown "Lọc theo tài liệu" trên UI): giữ dạng lọc-sau-truy-xuất, hay bỏ tính năng này?
- **Q5 — LLM:** LLM trả lời giữ `anthropic/claude-haiku-5.5` như chatbot hiện tại? LLM trích keyword dùng
  model nào: cùng model trả lời, hay `meta/muse-ember-1.1` như lúc build KG?
- **Q6 — Hiển thị thực thể/quan hệ** đã dùng dưới mỗi câu trả lời (mục 6.10, tuỳ chọn): có muốn làm luôn không?
- **Q7 — Git:** làm trên nhánh mới `feat/lightrag-kg` tách từ `feat/fastapi-qdrant-backend` được không?

---

## 5. Kết quả thực hiện (đã chốt với người dùng)

| Câu hỏi | Quyết định | Đã làm |
|---|---|---|
| Q1 cài LightRAG | Copy thư viện của fork | `src/lightrag/` (LightRAG 1.5.7 của fork, bỏ `api/` trừ `__init__.py`, bỏ `tools/`, `evaluation/`; kèm `LICENSE` MIT). Dependency runtime của nó khai báo trực tiếp trong `pyproject.toml`. |
| Q2 upload/ingest | Bỏ ở giai đoạn này | Đã xoá `ingestion.py`, endpoint upload/ingest và lệnh `ingest`. |
| Q3 dữ liệu cũ | Xoá hẳn; KG copy, giữ bản gốc | `docker compose down`, `rm -rf data/qdrant_storage data/qdrant data/state`; `docker-compose.yml` đã xoá. KG copy vào `data/kg_storage/` bằng `rsync`, bản gốc giữ nguyên. |
| Q4 lọc theo tài liệu | Bỏ nếu làm đổi nghiệp vụ | **Đã bỏ.** LightRAG không lọc được theo file lúc truy xuất; lọc sau truy xuất sẽ làm đổi kết quả (ít chunk hơn, thực thể vẫn từ file khác). |
| Q5 LLM | Trả lời và trích keyword đều dùng `anthropic/claude-haiku-5.5` | Mặc định `KG_KEYWORD_LLM_MODEL` trống = dùng `OPENROUTER_LLM_MODEL`. |
| Q6 hiển thị thực thể/quan hệ | Có | Khối "Thực thể & quan hệ đã dùng" dưới mỗi câu trả lời, lưu cả vào lịch sử hội thoại (`graph`). |
| Q7 nhánh git | `feat/lightrag-kg` | Đã tạo từ `feat/fastapi-qdrant-backend`. |

Khác với bản kế hoạch:

- Không có `scripts/build_chunk_pages.py`. Số trang nằm ở `rag.kg.pages`, được **tự tính khi khởi động** nếu
  `chunk_pages.json` thiếu hoặc cũ (so kích thước + mtime của `kv_store_text_chunks.json`). Có thể chạy tay
  bằng `uv run rag-cli build-pages [--force]`. Kết quả thực tế: 5.460/5.460 chunk; 4.879 chunk bắt đầu bằng
  heading trang đều khớp số trang 100%.
- Embedding gọi `openai_embed.func` (bản chưa bọc). Bản `openrouter_embed` bọc sẵn một `EmbeddingFunc`
  1536 chiều nên sẽ báo lỗi lệch chiều với KG 1024 chiều.
- LLM cache của LightRAG bị tắt khi truy vấn. Nếu bật, mỗi câu hỏi sẽ ghi lại file cache 392 MB.
- `pdf_dir` đổi thành `docs_dir` (vẫn nhận biến cũ `PDF_DIR`); `.env` đã được viết lại theo `.env.example` mới, giữ nguyên API key.

Đo trên máy này: nạp KG khoảng 20 giây, RSS khoảng 2,8–4 GB, một câu hỏi `mix` streaming hoàn chỉnh khoảng 18 giây.
Sau khi chạy server, các file storage trong `data/kg_storage/` vẫn **trùng byte** với bản gốc (chỉ thêm `chunk_pages.json`).
- `KGNotReadyError` và trạng thái "đang nạp KG" trả **HTTP 503** (không phải 409 như mục 6.9).
- Không có thư mục `kg_prompts/` và `Question.md`: prompt entity-type chỉ cần khi build KG nên vẫn nằm bên
  Build-knowledge-graph; câu hỏi kiểm thử nằm ở `eval/questions.jsonl`.
- Module KG nằm trong package `src/rag/kg/` (`engine.py`, `retriever.py`, `models.py`, `pages.py`) thay vì
  `kg_engine.py` / `kg_retriever.py`.

### Dọn dẹp trước bàn giao

| Thay đổi | Lý do |
|---|---|
| Tách dataclass KG sang `rag/kg/models.py`; gộp hai hàm làm sạch `<SEP>` thành `clean_graph_text` | `retriever.py` chỉ còn logic chuyển đổi; trước đó `context.py` và `routers/chat.py` có hai bản giống nhau |
| `rag/utils.py` → `rag/log.py`; `_split_file_paths` → `_first_file_path` | Tên khớp nội dung |
| Bỏ lớp retry `tenacity` trong `chain.py` (cả nhánh streaming) | `ChatOpenAI` đã retry `MAX_RETRIES` lần; hai lớp chồng nhau tạo tới 16 lần gọi cho một câu hỏi |
| `ConversationStore` dùng `RLock` và `append_exchange()` ghi câu hỏi + trả lời trong một lần lưu; `MemoryStore` có khoá; bỏ `AppState.lock` dùng chung | Endpoint đồng bộ chạy trong threadpool, hai request cùng lúc có thể làm mất tin nhắn (có test tái hiện) |
| CORS chuyển sang opt-in qua `API_CORS_ORIGINS` (mặc định tắt) | `allow_origins=["*"]` cho phép mọi website gọi API bằng API key trong `.env` |
| `KGEngine.stats()` đọc hết các trang của `get_docs_paginated` | LightRAG giới hạn `page_size` 200, số tài liệu sẽ sai khi KG vượt 200 file |
| Xoá CSS không còn dùng (khối upload/index cũ) | Dead code |

Kiểm tra sau dọn dẹp: `pytest` 51 passed / 1 skipped, `ruff check` và `ruff format --check` sạch. Chạy thật với
KG: `/api/status` = 40 / 5.460 / 42.120 / 103.386, RSS 2,9 GB; câu hỏi streaming có trích dẫn kèm trang, câu nối
tiếp ("nó có gây độc thận không?") được viết lại thành câu về vancomycin, hội thoại được lưu, popup preview tô sáng
đúng đoạn, response không có header `access-control-allow-origin`, tắt server finalize đủ 12 storage, file KG vẫn trùng
byte với bản gốc.
