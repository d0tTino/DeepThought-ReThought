"""Memory utilities."""
from __future__ import annotations

from dataclasses import dataclass
from importlib import import_module
from typing import TYPE_CHECKING

# Only the actual vector/graph memory backend needs these imports.

from ..config import Settings, get_settings
if TYPE_CHECKING:
    from .tiered import TieredMemory

_LAZY_BACKENDS = {
    "HierarchicalMemory": "hierarchical", "TieredMemory": "tiered",
    "ChromaVectorStore": "vector_store", "FaissVectorStore": "vector_store",
    "SimpleEmbeddingFunction": "vector_store", "VectorStore": "vector_store",
    "create_vector_store": "vector_store",
}
from .memory_lifecycle_policy import MemoryLifecyclePolicy, MemoryTier, ScoredMemoryEvent
__all__ = [
    "HierarchicalMemory",
    "VectorStore",
    "ChromaVectorStore",
    "FaissVectorStore",
    "create_vector_store",
    "SimpleEmbeddingFunction",
    "TieredMemory",
    "create_memory_backend",
    "MemoryLifecyclePolicy",
    "MemoryTier",
    "ScoredMemoryEvent",
    "build_user_fact_context",
    "extract_typed_fact_triples_from_turn",
    "extract_and_store_user_facts",
    "extract_user_facts",
    "format_user_facts_for_prompt",
    "get_user_fact_profile",
    "merge_user_profiles",
]


def __getattr__(name: str):
    if name in _LAZY_BACKENDS:
        value = getattr(import_module(f".{_LAZY_BACKENDS[name]}", __name__), name)
        globals()[name] = value
        return value
    if name in {
        "extract_typed_fact_triples_from_turn",
        "build_user_fact_context",
        "extract_and_store_user_facts",
        "extract_user_facts",
        "format_user_facts_for_prompt",
        "get_user_fact_profile",
        "merge_user_profiles",
    }:
        from . import fact_extractor as _fact_extractor

        return getattr(_fact_extractor, name)
    raise AttributeError(name)


@dataclass
class MemorySettings:
    """Subset of configuration relevant for memory backends."""

    vector_backend: str
    vector_use_gpu: bool
    graph_backend: str
    memory_capacity: int
    memory_top_k: int


def load_memory_settings(settings: Settings | None = None) -> MemorySettings:
    """Return memory backend configuration from the given ``Settings``."""

    s = settings or get_settings()
    return MemorySettings(
        vector_backend=s.vector_backend,
        vector_use_gpu=s.vector_use_gpu,
        graph_backend=s.graph_backend,
        memory_capacity=s.memory_capacity,
        memory_top_k=s.memory_top_k,
    )


def create_memory_backend(
    settings: Settings | None = None,
    *,
    graph_backend_name: str | None = None,
    collection_name: str = "deepthought",
    persist_directory: str | None = None,
    vector_backend: str | None = None,
    use_gpu: bool | None = None,
    capacity: int | None = None,
    top_k: int | None = None,
) -> TieredMemory:
    """Return :class:`TieredMemory` configured from the provided ``Settings``."""
    from ..graph import create_graph_backend
    from .tiered import TieredMemory
    from .vector_store import create_vector_store

    full_settings = settings or get_settings()
    settings = load_memory_settings(full_settings)

    store = create_vector_store(
        backend=vector_backend or settings.vector_backend,
        collection_name=collection_name,
        persist_directory=persist_directory,
        use_gpu=use_gpu if use_gpu is not None else settings.vector_use_gpu,
    )

    backend = create_graph_backend(
        graph_backend_name or settings.graph_backend, settings=full_settings
    )

    return TieredMemory(
        store,
        backend,
        capacity=capacity if capacity is not None else settings.memory_capacity,
        top_k=top_k if top_k is not None else settings.memory_top_k,
    )
