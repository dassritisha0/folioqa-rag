"""Pluggable embedding providers: Local TF-IDF, OpenAI, Google Gemini, SentenceTransformers."""

from abc import ABC, abstractmethod
from pathlib import Path
from typing import List
import joblib
import numpy as np
import requests
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

from .config import RAGConfig


def _l2_normalize(vectors: np.ndarray) -> np.ndarray:
    """L2-normalize a 2D float32 embedding matrix safely."""
    arr = np.asarray(vectors, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    norms = np.where(norms == 0, 1.0, norms)
    return (arr / norms).astype(np.float32)


class EmbeddingProvider(ABC):
    """Abstract base class for text embedding providers."""

    provider_name: str = "base"

    def fit(self, texts: List[str]) -> None:
        """Optional corpus fitting step (used by lexical/statistical embedders)."""

    @abstractmethod
    def embed_documents(self, texts: List[str]) -> np.ndarray:
        """Embed a batch of document texts into shape (N, D) float32 normalized vectors."""

    @abstractmethod
    def embed_query(self, query: str) -> np.ndarray:
        """Embed a single query string into shape (D,) float32 normalized vector."""

    def save(self, index_dir: Path) -> None:
        """Persist any embedder state to disk if needed."""

    def load(self, index_dir: Path) -> None:
        """Load persisted embedder state from disk if needed."""


class LocalTfidfEmbeddingProvider(EmbeddingProvider):
    """Zero-dependency offline TF-IDF embedding provider powered by scikit-learn."""

    provider_name = "local_tfidf"

    def __init__(self, max_features: int = 4096) -> None:
        self.max_features = max_features
        self.vectorizer = TfidfVectorizer(
            ngram_range=(1, 2),
            max_features=max_features,
            stop_words="english",
            sublinear_tf=True,
        )
        self._fitted = False

    def fit(self, texts: List[str]) -> None:
        if not texts:
            raise ValueError("Cannot fit TF-IDF embedder on empty corpus")
        try:
            self.vectorizer.fit(texts)
        except ValueError as exc:
            raise ValueError(
                "Document contains no searchable terms (e.g., only stopwords or symbols)."
            ) from exc
        self._fitted = True

    def embed_documents(self, texts: List[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, 0), dtype=np.float32)
        if not self._fitted:
            self.fit(texts)
        matrix = self.vectorizer.transform(texts).toarray()
        return normalize(matrix, norm="l2").astype(np.float32)

    def embed_query(self, query: str) -> np.ndarray:
        if not self._fitted:
            raise RuntimeError("LocalTfidfEmbeddingProvider is not fitted. Ingest documents first.")
        vec = self.vectorizer.transform([query]).toarray()
        return normalize(vec, norm="l2").astype(np.float32)[0]

    def save(self, index_dir: Path) -> None:
        index_dir.mkdir(parents=True, exist_ok=True)
        joblib.dump(self.vectorizer, index_dir / "tfidf_vectorizer.joblib")

    def load(self, index_dir: Path) -> None:
        path = index_dir / "tfidf_vectorizer.joblib"
        if path.exists():
            self.vectorizer = joblib.load(path)
            self._fitted = True


class OpenAIEmbeddingProvider(EmbeddingProvider):
    """OpenAI Embeddings API provider via HTTPS REST."""

    provider_name = "openai"

    def __init__(self, api_key: str, model: str = "text-embedding-3-small") -> None:
        if not api_key:
            raise ValueError("OPENAI_API_KEY is required when EMBEDDING_PROVIDER=openai")
        self.api_key = api_key
        self.model = model

    def _call_api(self, texts: List[str]) -> np.ndarray:
        url = "https://api.openai.com/v1/embeddings"
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        all_embeddings: List[List[float]] = []
        batch_size = 64
        for i in range(0, len(texts), batch_size):
            batch = texts[i : i + batch_size]
            resp = requests.post(
                url,
                headers=headers,
                json={"model": self.model, "input": batch},
                timeout=45,
            )
            resp.raise_for_status()
            data = sorted(resp.json()["data"], key=lambda item: item["index"])
            all_embeddings.extend(item["embedding"] for item in data)
        return _l2_normalize(np.array(all_embeddings, dtype=np.float32))

    def embed_documents(self, texts: List[str]) -> np.ndarray:
        return self._call_api(texts)

    def embed_query(self, query: str) -> np.ndarray:
        return self._call_api([query])[0]


class GeminiEmbeddingProvider(EmbeddingProvider):
    """Google Gemini Embeddings API provider via HTTPS REST."""

    provider_name = "gemini"

    def __init__(self, api_key: str, model: str = "text-embedding-004") -> None:
        if not api_key:
            raise ValueError("GEMINI_API_KEY is required when EMBEDDING_PROVIDER=gemini")
        self.api_key = api_key
        self.model = model

    def _embed_single(self, text: str, task_type: str) -> List[float]:
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{self.model}:embedContent"
        resp = requests.post(
            url,
            params={"key": self.api_key},
            json={
                "model": f"models/{self.model}",
                "content": {"parts": [{"text": text}]},
                "taskType": task_type,
            },
            timeout=30,
        )
        resp.raise_for_status()
        return resp.json()["embedding"]["values"]

    def embed_documents(self, texts: List[str]) -> np.ndarray:
        vectors = [self._embed_single(t, "RETRIEVAL_DOCUMENT") for t in texts]
        return _l2_normalize(np.array(vectors, dtype=np.float32))

    def embed_query(self, query: str) -> np.ndarray:
        vec = self._embed_single(query, "RETRIEVAL_QUERY")
        return _l2_normalize(np.array(vec, dtype=np.float32))[0]


class SentenceTransformerEmbeddingProvider(EmbeddingProvider):
    """Local neural embeddings via sentence-transformers (optional dependency)."""

    provider_name = "sentence_transformers"

    def __init__(self, model_name: str = "all-MiniLM-L6-v2") -> None:
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:
            raise ImportError(
                "sentence-transformers is not installed. Run `pip install sentence-transformers`."
            ) from exc
        self.model = SentenceTransformer(model_name)

    def embed_documents(self, texts: List[str]) -> np.ndarray:
        vecs = self.model.encode(texts, normalize_embeddings=True, convert_to_numpy=True)
        return np.asarray(vecs, dtype=np.float32)

    def embed_query(self, query: str) -> np.ndarray:
        vec = self.model.encode([query], normalize_embeddings=True, convert_to_numpy=True)
        return np.asarray(vec[0], dtype=np.float32)


def create_embedding_provider(config: RAGConfig) -> EmbeddingProvider:
    """Factory returning the configured embedding provider."""
    name = config.embedding_provider.lower().strip()
    if name == "local_tfidf":
        return LocalTfidfEmbeddingProvider()
    if name == "openai":
        return OpenAIEmbeddingProvider(api_key=config.openai_api_key, model=config.openai_embedding_model)
    if name == "gemini":
        return GeminiEmbeddingProvider(api_key=config.gemini_api_key, model=config.gemini_embedding_model)
    if name == "sentence_transformers":
        return SentenceTransformerEmbeddingProvider(model_name=config.sentence_transformer_model)
    raise ValueError(f"Unknown EMBEDDING_PROVIDER: {config.embedding_provider}")
