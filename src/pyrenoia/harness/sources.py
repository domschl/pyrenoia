"""Pluggable read-only source registry for pyrenoia's research harness."""

from __future__ import annotations

from typing import Protocol, runtime_checkable

from pyrenoia.tools.retriever import Retriever, SearchHit


@runtime_checkable
class SourceConnector(Protocol):
    """Read-only retrieval connector compatible with pyrenoia's 4-tool contract."""

    name: str

    def search(self, query: str, k: int = 3) -> list[SearchHit]: ...

    def read(self, doc_id: str, start: int = 0, length: int = 800) -> dict[str, object]: ...

    def list_docs(self, filter_text: str = "", limit: int = 20) -> list[dict[str, object]]: ...


class LocalRetrieverSource:
    """Adapter wrapping a local pyrenoia Retriever (Hybrid, FTS5, or InMemoryBM25)."""

    def __init__(self, retriever: Retriever, name: str = "local") -> None:
        self.name = name
        self._retriever = retriever

    def search(self, query: str, k: int = 3) -> list[SearchHit]:
        return self._retriever.search(query, k=k)

    def read(self, doc_id: str, start: int = 0, length: int = 800) -> dict[str, object]:
        return self._retriever.read(doc_id, start=start, length=length)

    def list_docs(self, filter_text: str = "", limit: int = 20) -> list[dict[str, object]]:
        return self._retriever.list_docs(filter_text=filter_text, limit=limit)

    def close(self) -> None:
        close_fn = getattr(self._retriever, "close", None)
        if callable(close_fn):
            close_fn()


class SourceRegistry(Retriever):
    """Composite Retriever routing search/read/list_docs across registered sources."""

    def __init__(self, sources: list[SourceConnector] | None = None) -> None:
        self._sources: dict[str, SourceConnector] = {}
        if sources:
            for src in sources:
                self.register(src)

    def register(self, source: SourceConnector) -> None:
        self._sources[source.name] = source

    @property
    def source_names(self) -> list[str]:
        return list(self._sources.keys())

    def search(self, query: str, k: int = 3) -> list[SearchHit]:
        hits: list[SearchHit] = []
        for src in self._sources.values():
            hits.extend(src.search(query, k=k))
        hits.sort(key=lambda h: h.score, reverse=True)
        return hits[:k]

    def read(self, doc_id: str, start: int = 0, length: int = 800) -> dict[str, object]:
        for src in self._sources.values():
            res = src.read(doc_id, start=start, length=length)
            if "error" not in res:
                return res
        return {"error": f"Document {doc_id!r} not found in any registered source."}

    def list_docs(self, filter_text: str = "", limit: int = 20) -> list[dict[str, object]]:
        out: list[dict[str, object]] = []
        for src in self._sources.values():
            for item in src.list_docs(filter_text=filter_text, limit=limit):
                out.append(item)
                if len(out) >= limit:
                    return out
        return out

    def close(self) -> None:
        for src in self._sources.values():
            close_fn = getattr(src, "close", None)
            if callable(close_fn):
                close_fn()
