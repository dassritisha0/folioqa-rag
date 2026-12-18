"""Typed data models shared across ingestion, retrieval, generation, and evaluation."""

from dataclasses import dataclass, field, asdict
from typing import Any, Dict, List, Optional


@dataclass
class DocumentChunk:
    """Represents a single indexed chunk extracted from a source document."""

    chunk_id: str
    text: str
    source: str
    page: Optional[int] = None
    chunk_index: int = 0
    doc_type: str = "text"
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "DocumentChunk":
        return cls(
            chunk_id=data["chunk_id"],
            text=data["text"],
            source=data["source"],
            page=data.get("page"),
            chunk_index=data.get("chunk_index", 0),
            doc_type=data.get("doc_type", "text"),
            metadata=data.get("metadata", {}),
        )


@dataclass
class RetrievedChunk:
    """A retrieved document chunk paired with its similarity score."""

    chunk: DocumentChunk
    score: float


@dataclass
class Citation:
    """Structured source citation attached to a generated answer."""

    index: int
    chunk_id: str
    source: str
    page: Optional[int]
    score: float
    excerpt: str

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class RAGResponse:
    """Complete RAG pipeline output including answer, citations, and telemetry."""

    question: str
    answer: str
    citations: List[Citation]
    abstained: bool
    latency_ms: float
    provider_info: Dict[str, str]
    retrieved_chunks: List[RetrievedChunk] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "question": self.question,
            "answer": self.answer,
            "citations": [c.to_dict() for c in self.citations],
            "abstained": self.abstained,
            "latency_ms": round(self.latency_ms, 2),
            "provider_info": self.provider_info,
        }
