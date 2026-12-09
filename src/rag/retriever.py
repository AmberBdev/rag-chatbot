"""Hybrid retrieval combining Chroma semantic search and Vietnamese-aware BM25 with RRF."""

from __future__ import annotations

import logging
import re
from typing import Any, Literal

from langchain_core.callbacks import CallbackManagerForRetrieverRun
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.retrievers import BaseRetriever
from pydantic import ConfigDict, PrivateAttr
from rank_bm25 import BM25Plus

from rag.config import Settings
from rag.ingestion import load_bm25_documents, save_bm25_documents
from rag.providers import embedding_id
from rag.utils import normalize_nfc, strip_accents
from rag.vectorstore import get_all_documents, open_vectorstore

logger = logging.getLogger("rag.retriever")

_TOKEN_RE = re.compile(r"[0-9A-Za-zÀ-ỹ_]+", re.UNICODE)


def tokenize_for_bm25(text: str) -> list[str]:
    """Tokenize text for BM25 with Unicode NFC normalization and accent-stripped recall boost."""
    normalized = normalize_nfc(text).lower()
    raw_tokens = _TOKEN_RE.findall(normalized)
    tokens: list[str] = []
    for tok in raw_tokens:
        tokens.append(tok)
        stripped = strip_accents(tok)
        if stripped and stripped != tok:
            tokens.append(stripped)
    return tokens


def _doc_key(doc: Document) -> str:
    chunk_id = doc.metadata.get("chunk_id")
    if chunk_id:
        return str(chunk_id)
    return f"{doc.metadata.get('source', '')}|{doc.metadata.get('page', '')}|{doc.page_content[:120]}"


def _matches_filter(doc: Document, source_filter: str | None) -> bool:
    if not source_filter:
        return True
    target = source_filter.strip()
    return (
        doc.metadata.get("source") == target
        or doc.metadata.get("rel_path") == target
        or doc.metadata.get("topic") == target
    )


class BM25DocumentRetriever(BaseRetriever):
    """Lightweight BM25 retriever over LangChain Documents with Vietnamese tokenization."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    documents: list[Document]
    k: int = 10
    source_filter: str | None = None

    _filtered_docs: list[Document] = PrivateAttr(default_factory=list)
    _bm25: BM25Plus | None = PrivateAttr(default=None)

    def model_post_init(self, __context: Any) -> None:
        self._filtered_docs = [
            doc for doc in self.documents if _matches_filter(doc, self.source_filter)
        ]
        if self._filtered_docs:
            tokenized = [tokenize_for_bm25(d.page_content) for d in self._filtered_docs]
            self._bm25 = BM25Plus(tokenized, delta=0.0)
        else:
            self._bm25 = None

    def _get_relevant_documents(
        self,
        query: str,
        *,
        run_manager: CallbackManagerForRetrieverRun,
    ) -> list[Document]:
        if not self._bm25 or not self._filtered_docs:
            return []
        query_tokens = tokenize_for_bm25(query)
        if not query_tokens:
            return []

        scores = self._bm25.get_scores(query_tokens)
        ranked = sorted(
            enumerate(scores),
            key=lambda item: item[1],
            reverse=True,
        )
        results: list[Document] = []
        for idx, score in ranked[: self.k]:
            if score <= 0:
                continue
            doc = self._filtered_docs[idx]
            results.append(doc)
        return results


def reciprocal_rank_fusion(
    ranked_lists: list[list[Document]],
    weights: list[float],
    *,
    top_k: int,
    rrf_k: int = 60,
) -> list[Document]:
    """Merge multiple ranked document lists using weighted Reciprocal Rank Fusion (RRF)."""
    scores: dict[str, float] = {}
    docs_by_key: dict[str, Document] = {}

    for docs, weight in zip(ranked_lists, weights):
        if weight <= 0:
            continue
        for rank, doc in enumerate(docs, start=1):
            key = _doc_key(doc)
            scores[key] = scores.get(key, 0.0) + weight / (rrf_k + rank)
            if key not in docs_by_key:
                docs_by_key[key] = doc

    ordered_keys = sorted(scores.keys(), key=lambda k: scores[k], reverse=True)
    return [docs_by_key[k] for k in ordered_keys[:top_k]]


class HybridRetriever(BaseRetriever):
    """Hybrid retriever combining Semantic (vector) and Keyword (BM25) search via RRF."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    semantic_retriever: BaseRetriever
    keyword_retriever: BaseRetriever
    vectorstore: Any = None
    chroma_filter: dict[str, Any] | None = None
    retrieval_mode: Literal["hybrid", "semantic", "keyword"] = "hybrid"
    semantic_weight: float = 0.6
    keyword_weight: float = 0.4
    min_relevance_score: float = 0.0
    use_mmr: bool = True
    candidate_k: int = 10
    top_k: int = 5
    use_rerank: bool = False
    rerank_model: str = "BAAI/bge-reranker-v2-m3"

    _cross_encoder: Any = PrivateAttr(default=None)

    def _semantic_search_with_gate(self, query: str) -> tuple[bool, list[Document]]:
        """Run semantic search with a single query embedding, applying min_relevance_score gate."""
        embeddings = getattr(self.vectorstore, "embeddings", None) if self.vectorstore is not None else None
        if self.vectorstore is None or embeddings is None:
            return True, self.semantic_retriever.invoke(query)

        try:
            query_vec = embeddings.embed_query(query)
            filter_kwargs: dict[str, Any] = {}
            if self.chroma_filter:
                filter_kwargs["filter"] = self.chroma_filter

            if self.min_relevance_score > 0.0:
                score_k = 1 if self.use_mmr else self.candidate_k
                raw_scored = self.vectorstore.similarity_search_by_vector_with_relevance_scores(
                    query_vec,
                    k=score_k,
                    **filter_kwargs,
                )
                if not raw_scored:
                    return False, []
                relevance_fn = self.vectorstore._select_relevance_score_fn()
                top_score = float(relevance_fn(raw_scored[0][1]))
                if top_score < self.min_relevance_score:
                    logger.info(
                        "Relevance gate blocked query (top_score=%.3f < threshold=%.3f).",
                        top_score,
                        self.min_relevance_score,
                    )
                    return False, []
                if not self.use_mmr:
                    return True, [doc for doc, _ in raw_scored]

            if self.use_mmr:
                docs = self.vectorstore.max_marginal_relevance_search_by_vector(
                    query_vec,
                    k=self.candidate_k,
                    fetch_k=max(20, self.candidate_k * 2),
                    **filter_kwargs,
                )
            else:
                docs = self.vectorstore.similarity_search_by_vector(
                    query_vec,
                    k=self.candidate_k,
                    **filter_kwargs,
                )
            return True, docs
        except Exception as exc:
            logger.warning("Lỗi tối ưu vector search (%s); fallback sang semantic_retriever.", exc)
            return True, self.semantic_retriever.invoke(query)

    def _rerank(self, query: str, docs: list[Document]) -> list[Document]:
        if not docs or not self.use_rerank:
            return docs[: self.top_k]

        if self._cross_encoder is None:
            try:
                from sentence_transformers import CrossEncoder

                self._cross_encoder = CrossEncoder(self.rerank_model)
            except ImportError:
                logger.warning(
                    "USE_RERANK=true nhưng chưa cài `sentence-transformers`; bỏ qua bước rerank."
                )
                return docs[: self.top_k]

        pairs = [(query, d.page_content) for d in docs]
        scores = self._cross_encoder.predict(pairs)
        ranked = sorted(zip(docs, scores), key=lambda item: float(item[1]), reverse=True)
        return [doc for doc, _ in ranked[: self.top_k]]

    def _get_relevant_documents(
        self,
        query: str,
        *,
        run_manager: CallbackManagerForRetrieverRun,
    ) -> list[Document]:
        fetch_k = max(20, self.top_k * 4) if self.use_rerank else self.top_k

        if self.retrieval_mode == "keyword":
            candidates = self.keyword_retriever.invoke(query)[:fetch_k]
        elif self.retrieval_mode == "semantic":
            passed, semantic_docs = self._semantic_search_with_gate(query)
            if not passed:
                return []
            candidates = semantic_docs[:fetch_k]
        else:
            passed, semantic_docs = self._semantic_search_with_gate(query)
            if not passed:
                return []
            keyword_docs = self.keyword_retriever.invoke(query)
            candidates = reciprocal_rank_fusion(
                [semantic_docs, keyword_docs],
                [self.semantic_weight, self.keyword_weight],
                top_k=fetch_k,
            )

        return self._rerank(query, candidates)


def build_retriever(
    settings: Settings,
    embeddings: Embeddings | None = None,
    *,
    collection_id: str | None = None,
    retrieval_mode: Literal["hybrid", "semantic", "keyword"] | None = None,
    top_k: int | None = None,
    source_filter: str | None = None,
) -> HybridRetriever:
    """Build a ready-to-use HybridRetriever backed by Chroma + BM25."""
    cid = collection_id or embedding_id(settings)
    mode = retrieval_mode or settings.retrieval_mode
    k = top_k or settings.top_k
    candidate_k = max(10, k * 2, 20 if settings.use_rerank else 10)

    store = open_vectorstore(settings, embeddings=embeddings, collection_id=cid, must_exist=True)

    search_kwargs: dict[str, Any] = {"k": candidate_k}
    if settings.use_mmr:
        search_kwargs["fetch_k"] = max(20, candidate_k * 2)
    chroma_filter: dict[str, Any] | None = None
    if source_filter:
        # Try matching rel_path or source or topic via Chroma $or filter.
        chroma_filter = {
            "$or": [
                {"source": source_filter},
                {"rel_path": source_filter},
                {"topic": source_filter},
            ]
        }
        search_kwargs["filter"] = chroma_filter

    semantic_retriever = store.as_retriever(
        search_type="mmr" if settings.use_mmr else "similarity",
        search_kwargs=search_kwargs,
    )

    bm25_docs = load_bm25_documents(settings, cid)
    if not bm25_docs:
        bm25_docs = get_all_documents(store)
        if bm25_docs:
            save_bm25_documents(bm25_docs, settings, cid)

    keyword_retriever = BM25DocumentRetriever(
        documents=bm25_docs,
        k=candidate_k,
        source_filter=source_filter,
    )

    return HybridRetriever(
        semantic_retriever=semantic_retriever,
        keyword_retriever=keyword_retriever,
        vectorstore=store,
        chroma_filter=chroma_filter,
        retrieval_mode=mode,
        semantic_weight=settings.semantic_weight,
        keyword_weight=settings.keyword_weight,
        min_relevance_score=settings.min_relevance_score,
        use_mmr=settings.use_mmr,
        candidate_k=candidate_k,
        top_k=k,
        use_rerank=settings.use_rerank,
        rerank_model=settings.rerank_model,
    )
