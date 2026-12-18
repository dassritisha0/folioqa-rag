"""End-to-end RAG pipeline orchestrating ingestion, retrieval, threshold gating, and citations."""

from pathlib import Path
import re
import time
from typing import Any, Dict, List, Optional

from .config import RAGConfig
from .embeddings import EmbeddingProvider, create_embedding_provider
from .ingestion import load_and_chunk_directory, load_and_chunk_file
from .llm import LLMProvider, _tokenize_terms, create_llm_provider
from .models import Citation, RAGResponse, RetrievedChunk
from .vector_store import VectorStore, create_vector_store


ABSTAIN_MESSAGE = (
    "I could not find enough relevant information in the indexed documents to answer this question."
)


class RAGPipeline:
    """Coordinates document indexing, semantic retrieval, grounded generation, and source citations."""

    def __init__(
        self,
        config: Optional[RAGConfig] = None,
        embedder: Optional[EmbeddingProvider] = None,
        vector_store: Optional[VectorStore] = None,
        llm: Optional[LLMProvider] = None,
    ) -> None:
        self.config = config or RAGConfig()
        self.config.ensure_dirs()
        self.embedder = embedder or create_embedding_provider(self.config)
        self.vector_store = vector_store or create_vector_store(self.config)
        self.llm = llm or create_llm_provider(self.config)
        self.load_existing()

    def load_existing(self) -> bool:
        """Load any previously persisted index and embedder state from disk."""
        self.embedder.load(self.config.index_dir)
        return self.vector_store.load()

    def ingest_directory(
        self,
        docs_dir: Optional[Path] = None,
        clear_existing: bool = True,
    ) -> Dict[str, Any]:
        """Load, chunk, embed, and index all supported documents in docs_dir."""
        target_dir = docs_dir or self.config.docs_dir
        chunks = load_and_chunk_directory(
            target_dir,
            chunk_size=self.config.chunk_size,
            chunk_overlap=self.config.chunk_overlap,
        )
        if clear_existing:
            self.vector_store.clear()

        if not chunks:
            return {"indexed_chunks": 0, "sources": [], "docs_dir": str(target_dir)}

        texts = [c.text for c in chunks]
        self.embedder.fit(texts)
        embeddings = self.embedder.embed_documents(texts)
        self.vector_store.add(chunks, embeddings)
        self.embedder.save(self.config.index_dir)
        self.vector_store.save()

        return {
            "indexed_chunks": len(chunks),
            "sources": self.vector_store.list_sources(),
            "docs_dir": str(target_dir),
        }

    def ingest_file(self, file_path: Path) -> Dict[str, Any]:
        """Ingest a single new file into the workspace and update the vector index."""
        # For TF-IDF, re-indexing the directory keeps vocabulary consistent across all docs.
        if self.embedder.provider_name == "local_tfidf" and self.vector_store.count() > 0:
            return self.ingest_directory(docs_dir=self.config.docs_dir, clear_existing=True)

        chunks = load_and_chunk_file(
            file_path,
            chunk_size=self.config.chunk_size,
            chunk_overlap=self.config.chunk_overlap,
        )
        if not chunks:
            return {"indexed_chunks": 0, "sources": self.vector_store.list_sources()}

        texts = [c.text for c in chunks]
        self.embedder.fit(texts)
        embeddings = self.embedder.embed_documents(texts)
        self.vector_store.add(chunks, embeddings)
        self.embedder.save(self.config.index_dir)
        self.vector_store.save()

        return {
            "indexed_chunks": len(chunks),
            "total_chunks": self.vector_store.count(),
            "sources": self.vector_store.list_sources(),
        }

    def retrieve(
        self,
        question: str,
        top_k: Optional[int] = None,
    ) -> List[RetrievedChunk]:
        """Embed a query, retrieve candidates, and apply hybrid lexical reranking."""
        total = self.vector_store.count()
        if total == 0:
            return []

        k = top_k or self.config.top_k
        query_vec = self.embedder.embed_query(question)
        pool_k = min(max(k * 25, 120), total)
        candidates = self.vector_store.search(query_vec, top_k=pool_k)

        q_terms = set(_tokenize_terms(question))
        if not q_terms:
            return candidates[:k]

        q_clean = re.sub(r"\s+", " ", re.sub(r"[^\w\s]", " ", question.lower())).strip()
        def_match = re.search(r"\b(?:what is|what are|define)\s+([a-z0-9_]+)", q_clean)
        def_subj = def_match.group(1) if def_match else ""
        reranked: List[RetrievedChunk] = []
        for item in candidates:
            chunk_terms = set(_tokenize_terms(item.chunk.text))
            coverage = len(q_terms & chunk_terms) / len(q_terms)
            chunk_norm = re.sub(r"\s+", " ", re.sub(r"[^\w\s]", " ", item.chunk.text.lower()))
            phrase_bonus = 0.12 if (len(q_clean) > 8 and q_clean in chunk_norm) else 0.0
            if def_subj and (f"what is {def_subj}" in chunk_norm or f"{def_subj} is " in chunk_norm):
                phrase_bonus = max(phrase_bonus, 0.14)

            # Blend vector similarity with normalized term coverage so large PDFs don't dilute exact matches
            hybrid = min(1.0, (0.65 * item.score) + (0.35 * coverage) + phrase_bonus)
            # Keep strong vector matches intact while letting high-coverage chunks pass threshold
            effective_score = max(item.score, hybrid if coverage >= 0.60 else item.score)
            reranked.append(RetrievedChunk(chunk=item.chunk, score=effective_score))

        reranked.sort(key=lambda r: r.score, reverse=True)
        return reranked[:k]

    def ask(
        self,
        question: str,
        top_k: Optional[int] = None,
        min_score: Optional[float] = None,
        history: Optional[List[Dict[str, str]]] = None,
    ) -> RAGResponse:
        """Answer a question with retrieval threshold gating and structured citations."""
        start = time.perf_counter()
        threshold = self.config.min_similarity_score if min_score is None else min_score

        if self.vector_store.count() == 0:
            elapsed = (time.perf_counter() - start) * 1000
            return RAGResponse(
                question=question,
                answer="No documents have been indexed yet. Please ingest documents first.",
                citations=[],
                abstained=True,
                latency_ms=elapsed,
                provider_info=self.provider_info(),
            )

        candidates = self.retrieve(question, top_k=top_k)
        relevant = [item for item in candidates if item.score >= threshold]

        if not relevant:
            elapsed = (time.perf_counter() - start) * 1000
            return RAGResponse(
                question=question,
                answer=ABSTAIN_MESSAGE,
                citations=[],
                abstained=True,
                latency_ms=elapsed,
                provider_info=self.provider_info(),
                retrieved_chunks=candidates,
            )

        answer = self.llm.generate(question, relevant, history=history)
        citations = [
            Citation(
                index=idx,
                chunk_id=item.chunk.chunk_id,
                source=item.chunk.source,
                page=item.chunk.page,
                score=round(item.score, 4),
                excerpt=item.chunk.text[:280] + ("..." if len(item.chunk.text) > 280 else ""),
            )
            for idx, item in enumerate(relevant, start=1)
        ]

        abstained = "could not find enough information" in answer.lower()
        elapsed = (time.perf_counter() - start) * 1000

        return RAGResponse(
            question=question,
            answer=answer,
            citations=citations,
            abstained=abstained,
            latency_ms=elapsed,
            provider_info=self.provider_info(),
            retrieved_chunks=relevant,
        )

    def provider_info(self) -> Dict[str, str]:
        """Return active embedding, vector store, and LLM provider identifiers."""
        return {
            "embedding_provider": self.embedder.provider_name,
            "vector_store": self.vector_store.store_name,
            "llm_provider": self.llm.provider_name,
        }

    def stats(self) -> Dict[str, Any]:
        """Return index statistics and active pipeline configuration."""
        return {
            "total_chunks": self.vector_store.count(),
            "sources": self.vector_store.list_sources(),
            "providers": self.provider_info(),
            "config": {
                "chunk_size": self.config.chunk_size,
                "chunk_overlap": self.config.chunk_overlap,
                "top_k": self.config.top_k,
                "min_similarity_score": self.config.min_similarity_score,
            },
        }
