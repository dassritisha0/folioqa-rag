"""Environment-driven configuration for the RAG Document Q&A system."""

from dataclasses import dataclass
import os
from pathlib import Path
from dotenv import load_dotenv


BASE_DIR = Path(__file__).resolve().parents[2]
load_dotenv(BASE_DIR / ".env")


@dataclass
class RAGConfig:
    """Centralized configuration loaded from environment variables with safe defaults."""

    embedding_provider: str = os.getenv("EMBEDDING_PROVIDER", "local_tfidf")
    vector_store: str = os.getenv("VECTOR_STORE", "numpy")
    llm_provider: str = os.getenv("LLM_PROVIDER", "local_extractive")

    chunk_size: int = int(os.getenv("CHUNK_SIZE", "700"))
    chunk_overlap: int = int(os.getenv("CHUNK_OVERLAP", "120"))
    top_k: int = int(os.getenv("TOP_K", "4"))
    min_similarity_score: float = float(os.getenv("MIN_SIMILARITY_SCORE", "0.18"))

    docs_dir: Path = BASE_DIR / os.getenv("DOCS_DIR", "data/sample_docs")
    index_dir: Path = BASE_DIR / os.getenv("INDEX_DIR", "storage/index")

    # OpenAI
    openai_api_key: str = os.getenv("OPENAI_API_KEY", "")
    openai_embedding_model: str = os.getenv("OPENAI_EMBEDDING_MODEL", "text-embedding-3-small")
    openai_chat_model: str = os.getenv("OPENAI_CHAT_MODEL", "gpt-4o-mini")

    # Google Gemini
    gemini_api_key: str = os.getenv("GEMINI_API_KEY", "")
    gemini_embedding_model: str = os.getenv("GEMINI_EMBEDDING_MODEL", "text-embedding-004")
    gemini_chat_model: str = os.getenv("GEMINI_CHAT_MODEL", "gemini-2.5-flash")

    # Ollama
    ollama_base_url: str = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
    ollama_model: str = os.getenv("OLLAMA_MODEL", "llama3.1")

    # Pinecone
    pinecone_api_key: str = os.getenv("PINECONE_API_KEY", "")
    pinecone_index_host: str = os.getenv("PINECONE_INDEX_HOST", "")
    pinecone_namespace: str = os.getenv("PINECONE_NAMESPACE", "enterprise-docs")

    # Local SentenceTransformers
    sentence_transformer_model: str = os.getenv("SENTENCE_TRANSFORMER_MODEL", "all-MiniLM-L6-v2")

    def ensure_dirs(self) -> None:
        """Create required document and storage directories if missing."""
        self.docs_dir.mkdir(parents=True, exist_ok=True)
        self.index_dir.mkdir(parents=True, exist_ok=True)
