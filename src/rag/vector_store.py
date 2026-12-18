"""Pluggable vector database adapters: NumPy (built-in), FAISS, ChromaDB, and Pinecone."""

from abc import ABC, abstractmethod
import json
from pathlib import Path
from typing import Any, Dict, List
import numpy as np
import requests

from .config import RAGConfig
from .models import DocumentChunk, RetrievedChunk


class VectorStore(ABC):
    """Abstract interface for vector storage and cosine similarity retrieval."""

    store_name: str = "base"

    @abstractmethod
    def add(self, chunks: List[DocumentChunk], embeddings: np.ndarray) -> None:
        """Store document chunks and their L2-normalized embedding vectors."""

    @abstractmethod
    def search(self, query_embedding: np.ndarray, top_k: int = 4) -> List[RetrievedChunk]:
        """Return top_k most similar chunks sorted by descending similarity score."""

    @abstractmethod
    def count(self) -> int:
        """Return number of indexed chunks."""

    @abstractmethod
    def list_sources(self) -> List[Dict[str, Any]]:
        """Summarize indexed source files and chunk counts."""

    @abstractmethod
    def clear(self) -> None:
        """Remove all indexed chunks and persisted index files."""

    @abstractmethod
    def save(self) -> None:
        """Persist index state to disk (no-op for managed cloud stores)."""

    @abstractmethod
    def load(self) -> bool:
        """Load persisted index state if available. Returns True if loaded."""


def _summarize_chunks(chunks: List[DocumentChunk]) -> List[Dict[str, Any]]:
    counts: Dict[str, Dict[str, Any]] = {}
    for chunk in chunks:
        entry = counts.setdefault(
            chunk.source,
            {"source": chunk.source, "doc_type": chunk.doc_type, "chunks": 0, "pages": set()},
        )
        entry["chunks"] += 1
        if chunk.page is not None:
            entry["pages"].add(chunk.page)
    summary = []
    for item in sorted(counts.values(), key=lambda x: x["source"]):
        summary.append(
            {
                "source": item["source"],
                "doc_type": item["doc_type"],
                "chunks": item["chunks"],
                "pages": len(item["pages"]),
            }
        )
    return summary


class NumpyVectorStore(VectorStore):
    """Zero-dependency persistent local vector store using NumPy cosine similarity."""

    store_name = "numpy"

    def __init__(self, index_dir: Path) -> None:
        self.index_dir = index_dir
        self.chunks: List[DocumentChunk] = []
        self.embeddings: np.ndarray = np.zeros((0, 0), dtype=np.float32)

    def add(self, chunks: List[DocumentChunk], embeddings: np.ndarray) -> None:
        if len(chunks) != len(embeddings):
            raise ValueError("chunks and embeddings lengths must match")
        if not chunks:
            return
        vecs = np.asarray(embeddings, dtype=np.float32)
        if self.embeddings.size == 0:
            self.embeddings = vecs
        else:
            self.embeddings = np.vstack([self.embeddings, vecs])
        self.chunks.extend(chunks)

    def search(self, query_embedding: np.ndarray, top_k: int = 4) -> List[RetrievedChunk]:
        if not self.chunks or self.embeddings.size == 0:
            return []
        q = np.asarray(query_embedding, dtype=np.float32).reshape(-1)
        scores = self.embeddings @ q
        k = min(top_k, len(self.chunks))
        top_indices = np.argsort(-scores)[:k]
        return [
            RetrievedChunk(chunk=self.chunks[int(idx)], score=float(scores[int(idx)]))
            for idx in top_indices
        ]

    def count(self) -> int:
        return len(self.chunks)

    def list_sources(self) -> List[Dict[str, Any]]:
        return _summarize_chunks(self.chunks)

    def clear(self) -> None:
        self.chunks = []
        self.embeddings = np.zeros((0, 0), dtype=np.float32)
        for fname in ("embeddings.npy", "chunks.json"):
            p = self.index_dir / fname
            if p.exists():
                p.unlink()

    def save(self) -> None:
        self.index_dir.mkdir(parents=True, exist_ok=True)
        np.save(self.index_dir / "embeddings.npy", self.embeddings)
        with (self.index_dir / "chunks.json").open("w", encoding="utf-8") as f:
            json.dump([c.to_dict() for c in self.chunks], f, indent=2)

    def load(self) -> bool:
        emb_path = self.index_dir / "embeddings.npy"
        chunks_path = self.index_dir / "chunks.json"
        if not emb_path.exists() or not chunks_path.exists():
            return False
        self.embeddings = np.load(emb_path)
        with chunks_path.open("r", encoding="utf-8") as f:
            self.chunks = [DocumentChunk.from_dict(d) for d in json.load(f)]
        return True


class FaissVectorStore(VectorStore):
    """FAISS IndexFlatIP persistent vector store (requires `faiss-cpu`)."""

    store_name = "faiss"

    def __init__(self, index_dir: Path) -> None:
        try:
            import faiss
        except ImportError as exc:
            raise ImportError("faiss-cpu is not installed. Run `pip install faiss-cpu`.") from exc
        self.faiss = faiss
        self.index_dir = index_dir
        self.index = None
        self.chunks: List[DocumentChunk] = []

    def add(self, chunks: List[DocumentChunk], embeddings: np.ndarray) -> None:
        if not chunks:
            return
        vecs = np.ascontiguousarray(embeddings, dtype=np.float32)
        if self.index is None:
            self.index = self.faiss.IndexFlatIP(vecs.shape[1])
        self.index.add(vecs)
        self.chunks.extend(chunks)

    def search(self, query_embedding: np.ndarray, top_k: int = 4) -> List[RetrievedChunk]:
        if self.index is None or not self.chunks:
            return []
        q = np.ascontiguousarray(query_embedding.reshape(1, -1), dtype=np.float32)
        k = min(top_k, len(self.chunks))
        scores, indices = self.index.search(q, k)
        results: List[RetrievedChunk] = []
        for score, idx in zip(scores[0], indices[0]):
            if idx >= 0:
                results.append(RetrievedChunk(chunk=self.chunks[int(idx)], score=float(score)))
        return results

    def count(self) -> int:
        return len(self.chunks)

    def list_sources(self) -> List[Dict[str, Any]]:
        return _summarize_chunks(self.chunks)

    def clear(self) -> None:
        self.index = None
        self.chunks = []
        for fname in ("index.faiss", "chunks.json"):
            p = self.index_dir / fname
            if p.exists():
                p.unlink()

    def save(self) -> None:
        if self.index is None:
            return
        self.index_dir.mkdir(parents=True, exist_ok=True)
        self.faiss.write_index(self.index, str(self.index_dir / "index.faiss"))
        with (self.index_dir / "chunks.json").open("w", encoding="utf-8") as f:
            json.dump([c.to_dict() for c in self.chunks], f, indent=2)

    def load(self) -> bool:
        faiss_path = self.index_dir / "index.faiss"
        chunks_path = self.index_dir / "chunks.json"
        if not faiss_path.exists() or not chunks_path.exists():
            return False
        self.index = self.faiss.read_index(str(faiss_path))
        with chunks_path.open("r", encoding="utf-8") as f:
            self.chunks = [DocumentChunk.from_dict(d) for d in json.load(f)]
        return True


class ChromaVectorStore(VectorStore):
    """ChromaDB persistent vector store adapter (requires `chromadb`)."""

    store_name = "chroma"

    def __init__(self, index_dir: Path, collection_name: str = "rag_documents") -> None:
        try:
            import chromadb
        except ImportError as exc:
            raise ImportError("chromadb is not installed. Run `pip install chromadb`.") from exc
        self.index_dir = index_dir
        self.index_dir.mkdir(parents=True, exist_ok=True)
        self.client = chromadb.PersistentClient(path=str(self.index_dir / "chroma_db"))
        self.collection_name = collection_name
        self.collection = self.client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    def add(self, chunks: List[DocumentChunk], embeddings: np.ndarray) -> None:
        if not chunks:
            return
        self.collection.upsert(
            ids=[c.chunk_id for c in chunks],
            embeddings=embeddings.tolist(),
            documents=[c.text for c in chunks],
            metadatas=[
                {
                    "source": c.source,
                    "page": c.page if c.page is not None else 0,
                    "chunk_index": c.chunk_index,
                    "doc_type": c.doc_type,
                }
                for c in chunks
            ],
        )

    def search(self, query_embedding: np.ndarray, top_k: int = 4) -> List[RetrievedChunk]:
        total = self.count()
        if total == 0:
            return []
        res = self.collection.query(
            query_embeddings=[query_embedding.tolist()],
            n_results=min(top_k, total),
            include=["documents", "metadatas", "distances"],
        )
        results: List[RetrievedChunk] = []
        ids = res["ids"][0]
        docs = res["documents"][0]
        metas = res["metadatas"][0]
        dists = res["distances"][0]
        for cid, text, meta, dist in zip(ids, docs, metas, dists):
            chunk = DocumentChunk(
                chunk_id=cid,
                text=text,
                source=meta.get("source", "unknown"),
                page=meta.get("page") or None,
                chunk_index=meta.get("chunk_index", 0),
                doc_type=meta.get("doc_type", "text"),
            )
            similarity = max(0.0, 1.0 - float(dist))
            results.append(RetrievedChunk(chunk=chunk, score=similarity))
        return results

    def count(self) -> int:
        return self.collection.count()

    def list_sources(self) -> List[Dict[str, Any]]:
        if self.count() == 0:
            return []
        data = self.collection.get(include=["metadatas"])
        pseudo_chunks = [
            DocumentChunk(
                chunk_id=cid,
                text="",
                source=m.get("source", "unknown"),
                page=m.get("page") or None,
                chunk_index=m.get("chunk_index", 0),
                doc_type=m.get("doc_type", "text"),
            )
            for cid, m in zip(data["ids"], data["metadatas"])
        ]
        return _summarize_chunks(pseudo_chunks)

    def clear(self) -> None:
        self.client.delete_collection(self.collection_name)
        self.collection = self.client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    def save(self) -> None:
        return

    def load(self) -> bool:
        return self.count() > 0


class PineconeVectorStore(VectorStore):
    """Pinecone Serverless/Index REST API vector store adapter."""

    store_name = "pinecone"

    def __init__(self, api_key: str, index_host: str, namespace: str = "enterprise-docs") -> None:
        if not api_key or not index_host:
            raise ValueError("PINECONE_API_KEY and PINECONE_INDEX_HOST are required for VECTOR_STORE=pinecone")
        self.api_key = api_key
        self.index_host = index_host.rstrip("/")
        self.namespace = namespace
        self._headers = {"Api-Key": self.api_key, "Content-Type": "application/json"}

    def add(self, chunks: List[DocumentChunk], embeddings: np.ndarray) -> None:
        vectors = []
        for chunk, emb in zip(chunks, embeddings):
            vectors.append(
                {
                    "id": chunk.chunk_id,
                    "values": emb.tolist(),
                    "metadata": {
                        "text": chunk.text,
                        "source": chunk.source,
                        "page": chunk.page or 0,
                        "chunk_index": chunk.chunk_index,
                        "doc_type": chunk.doc_type,
                    },
                }
            )
        for i in range(0, len(vectors), 50):
            resp = requests.post(
                f"{self.index_host}/vectors/upsert",
                headers=self._headers,
                json={"vectors": vectors[i : i + 50], "namespace": self.namespace},
                timeout=30,
            )
            resp.raise_for_status()

    def search(self, query_embedding: np.ndarray, top_k: int = 4) -> List[RetrievedChunk]:
        resp = requests.post(
            f"{self.index_host}/query",
            headers=self._headers,
            json={
                "vector": query_embedding.tolist(),
                "topK": top_k,
                "includeMetadata": True,
                "namespace": self.namespace,
            },
            timeout=30,
        )
        resp.raise_for_status()
        results: List[RetrievedChunk] = []
        for match in resp.json().get("matches", []):
            meta = match.get("metadata", {})
            chunk = DocumentChunk(
                chunk_id=match["id"],
                text=meta.get("text", ""),
                source=meta.get("source", "unknown"),
                page=meta.get("page") or None,
                chunk_index=meta.get("chunk_index", 0),
                doc_type=meta.get("doc_type", "text"),
            )
            results.append(RetrievedChunk(chunk=chunk, score=float(match.get("score", 0.0))))
        return results

    def count(self) -> int:
        resp = requests.post(
            f"{self.index_host}/describe_index_stats",
            headers=self._headers,
            json={},
            timeout=20,
        )
        resp.raise_for_status()
        namespaces = resp.json().get("namespaces", {})
        return int(namespaces.get(self.namespace, {}).get("vectorCount", 0))

    def list_sources(self) -> List[Dict[str, Any]]:
        return [{"source": f"pinecone:{self.namespace}", "doc_type": "cloud", "chunks": self.count(), "pages": 0}]

    def clear(self) -> None:
        resp = requests.post(
            f"{self.index_host}/vectors/delete",
            headers=self._headers,
            json={"deleteAll": True, "namespace": self.namespace},
            timeout=30,
        )
        resp.raise_for_status()

    def save(self) -> None:
        return

    def load(self) -> bool:
        return self.count() > 0


def create_vector_store(config: RAGConfig) -> VectorStore:
    """Factory returning the configured vector database adapter."""
    name = config.vector_store.lower().strip()
    if name == "numpy":
        return NumpyVectorStore(config.index_dir)
    if name == "faiss":
        return FaissVectorStore(config.index_dir)
    if name == "chroma":
        return ChromaVectorStore(config.index_dir)
    if name == "pinecone":
        return PineconeVectorStore(
            api_key=config.pinecone_api_key,
            index_host=config.pinecone_index_host,
            namespace=config.pinecone_namespace,
        )
    raise ValueError(f"Unknown VECTOR_STORE: {config.vector_store}")
