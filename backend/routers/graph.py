"""Knowledge-graph explorer endpoints (read-only, no LLM or embedding calls)."""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, Query

from backend.deps import get_state
from backend.errors import http_error
from backend.schemas import GraphNodeOut, GraphOut
from backend.state import AppState
from rag.kg.engine import KGEngine, KGError, KGNotReadyError
from rag.kg.graph_view import node_view, subgraph_view

router = APIRouter(prefix="/api/graph", tags=["graph"])

ALL_ENTITIES = "*"


def _ready_engine(state: AppState) -> KGEngine:
    if not state.engine.ready:
        raise http_error(KGNotReadyError("Knowledge graph chưa sẵn sàng."))
    return state.engine


@router.get("/labels", response_model=list[str])
def graph_labels(
    q: str = Query(default="", max_length=200),
    limit: int = Query(default=20, ge=1, le=100),
    state: AppState = Depends(get_state),
) -> list[str]:
    """Entity names containing ``q``; the most connected entities when ``q`` is empty."""
    engine = _ready_engine(state)
    try:
        return engine.graph_labels(q, limit=limit)
    except KGError as exc:
        raise http_error(exc) from exc


@router.get("/entities", response_model=list[GraphNodeOut])
def graph_entities(
    name: list[str] = Query(min_length=1, max_length=200),
    state: AppState = Depends(get_state),
) -> list[GraphNodeOut]:
    """Type, description and sources of the named entities (unknown names are skipped)."""
    engine = _ready_engine(state)
    try:
        found = engine.entities(list(dict.fromkeys(name)))
    except KGError as exc:
        raise http_error(exc) from exc
    return [GraphNodeOut(**node_view(n, props)) for n, props in found.items() if props]


@router.get("/subgraph", response_model=GraphOut)
def graph_subgraph(
    label: str = Query(default=ALL_ENTITIES, min_length=1, max_length=500),
    max_depth: int = Query(default=2, ge=1, le=4),
    max_nodes: int = Query(default=150, ge=1, le=1000),
    state: AppState = Depends(get_state),
) -> GraphOut:
    """Neighbourhood of ``label`` up to ``max_depth`` hops, at most ``max_nodes`` nodes."""
    engine = _ready_engine(state)
    try:
        graph = engine.subgraph(label, max_depth=max_depth, max_nodes=max_nodes)
    except KGError as exc:
        raise http_error(exc) from exc
    view = subgraph_view(graph)
    if label != ALL_ENTITIES and not view["nodes"]:
        raise HTTPException(status_code=404, detail=f"Không có thực thể '{label}' trong đồ thị.")
    return GraphOut(label=label, **view)
