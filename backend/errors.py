"""Mapping of domain errors to HTTP errors shared by the routers."""

from __future__ import annotations

from fastapi import HTTPException

from rag.kg.engine import KGError, KGNotReadyError


def http_error(exc: Exception) -> HTTPException:
    """Map domain errors to HTTP errors (503 while the graph loads)."""
    if isinstance(exc, KGNotReadyError):
        return HTTPException(status_code=503, detail=str(exc))
    if isinstance(exc, KGError):
        return HTTPException(status_code=502, detail=str(exc))
    return HTTPException(status_code=400, detail=str(exc))
