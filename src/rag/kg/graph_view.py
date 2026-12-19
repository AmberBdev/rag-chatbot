"""Convert LightRAG subgraphs into the compact JSON the graph viewer draws."""

from __future__ import annotations

from collections import Counter
from typing import Any

from rag.kg.models import GRAPH_FIELD_SEP, shorten_graph_text

DESCRIPTION_MAX_CHARS = 600
KEYWORDS_MAX_CHARS = 160


def _files(value: Any) -> list[str]:
    """Distinct source files of a node/edge (LightRAG joins them with ``<SEP>``)."""
    seen: dict[str, None] = {}
    for part in str(value or "").split(GRAPH_FIELD_SEP):
        part = part.strip()
        if part:
            seen.setdefault(part, None)
    return list(seen)


def _float(value: Any, default: float = 1.0) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def node_view(node_id: str, props: dict[str, Any], degree: int = 0) -> dict[str, Any]:
    """One entity as drawn by the viewer."""
    return {
        "id": node_id,
        "type": str(props.get("entity_type") or "other").lower(),
        "description": shorten_graph_text(
            str(props.get("description") or ""), DESCRIPTION_MAX_CHARS
        ),
        "files": _files(props.get("file_path")),
        "degree": degree,
    }


def subgraph_view(graph: Any) -> dict[str, Any]:
    """Map a LightRAG ``KnowledgeGraph`` to ``{nodes, edges, is_truncated}``.

    Descriptions are cleaned and shortened; ``degree`` counts edges inside the
    returned subgraph so the viewer can size nodes without another request.
    """
    node_ids = {node.id for node in graph.nodes}
    edges = [e for e in graph.edges if e.source in node_ids and e.target in node_ids]
    degree: Counter[str] = Counter()
    for edge in edges:
        degree[edge.source] += 1
        degree[edge.target] += 1

    nodes_out = [node_view(n.id, n.properties or {}, degree[n.id]) for n in graph.nodes]

    edges_out = []
    for edge in edges:
        props = edge.properties or {}
        edges_out.append(
            {
                "id": edge.id,
                "source": edge.source,
                "target": edge.target,
                "description": shorten_graph_text(
                    str(props.get("description") or ""), DESCRIPTION_MAX_CHARS
                ),
                "keywords": shorten_graph_text(
                    str(props.get("keywords") or ""), KEYWORDS_MAX_CHARS
                ),
                "weight": _float(props.get("weight")),
                "files": _files(props.get("file_path")),
            }
        )
    return {
        "nodes": nodes_out,
        "edges": edges_out,
        "is_truncated": bool(getattr(graph, "is_truncated", False)),
    }
