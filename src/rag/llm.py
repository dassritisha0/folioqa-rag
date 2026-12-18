"""LLM providers for grounded answer generation with inline citations."""

from abc import ABC, abstractmethod
import re
from typing import Dict, List, Optional, Tuple
import requests

from .config import RAGConfig
from .models import RetrievedChunk


GROUNDED_SYSTEM_PROMPT = (
    "You are an enterprise Document Q&A assistant. Answer the user's question ONLY using "
    "the numbered source passages provided below. Follow these strict rules:\n"
    "1. Cite every factual claim using inline bracket citations like [1] or [1][2] matching the passage numbers.\n"
    "2. Do NOT use outside knowledge or invent facts, numbers, or policies not explicitly in the passages.\n"
    "3. If the passages do not contain enough information to answer the question, reply: "
    "\"I could not find enough information in the provided documents to answer this question.\"\n"
    "4. Keep answers concise, structured, and directly responsive to the question."
)

STOPWORDS = {
    "a", "an", "the", "is", "are", "was", "were", "be", "been", "being",
    "in", "on", "at", "to", "for", "of", "with", "by", "from", "as",
    "and", "or", "but", "if", "then", "than", "that", "this", "these",
    "those", "it", "its", "do", "does", "did", "can", "could", "should",
    "would", "will", "what", "which", "who", "whom", "when", "where",
    "why", "how", "many", "much", "any", "all", "have", "has", "had",
}


def _stem_token(token: str) -> str:
    """Lightweight suffix normalizer so plurals/tenses (uses/used, bricks/brick) align."""
    if len(token) >= 4 and token.endswith(("es", "ed")):
        return token[:-1]
    if len(token) >= 5 and token.endswith("ing"):
        return token[:-3]
    if len(token) >= 4 and token.endswith("s") and not token.endswith("ss"):
        return token[:-1]
    return token


def _tokenize_terms(text: str) -> List[str]:
    """Tokenize text into normalized non-stopword terms."""
    tokens = re.findall(r"[a-zA-Z0-9_]+", text.lower())
    return [_stem_token(t) for t in tokens if t not in STOPWORDS and len(t) > 1]


def format_context_block(retrieved: List[RetrievedChunk]) -> str:
    """Format retrieved chunks as numbered context passages for LLM prompting."""
    blocks: List[str] = []
    for idx, item in enumerate(retrieved, start=1):
        c = item.chunk
        page_label = f"Page {c.page}" if c.page is not None else "N/A"
        blocks.append(
            f"[{idx}] Source: {c.source} ({page_label}, similarity={item.score:.3f})\n{c.text}"
        )
    return "\n\n---\n\n".join(blocks)


class LLMProvider(ABC):
    """Abstract base class for grounded RAG answer generation."""

    provider_name: str = "base"

    @abstractmethod
    def generate(
        self,
        question: str,
        retrieved: List[RetrievedChunk],
        history: Optional[List[Dict[str, str]]] = None,
    ) -> str:
        """Generate a grounded answer with inline [n] citations."""

    def raw_complete(self, prompt: str) -> str:
        """Run an arbitrary prompt (used for optional LLM-as-a-Judge evaluation)."""
        raise NotImplementedError("raw_complete is only available for generative LLM providers")


class LocalExtractiveLLMProvider(LLMProvider):
    """Offline deterministic grounded synthesizer that extracts and cites top supporting sentences."""

    provider_name = "local_extractive"

    @staticmethod
    def _tokenize(text: str) -> List[str]:
        return _tokenize_terms(text)

    def generate(
        self,
        question: str,
        retrieved: List[RetrievedChunk],
        history: Optional[List[Dict[str, str]]] = None,
    ) -> str:
        if not retrieved:
            return "I could not find enough information in the provided documents to answer this question."

        q_tokens = set(self._tokenize(question))
        candidates: List[Tuple[float, int, str]] = []
        seen_sentences = set()

        for cite_idx, item in enumerate(retrieved, start=1):
            # Merge single line-wraps inside PDF paragraphs while preserving paragraph/bullet breaks
            normalized_text = re.sub(r"(?<![.!?:])\n(?!\n|- )", " ", item.chunk.text.strip())
            raw_sentences = re.split(r"(?<=[.!?])\s+|\n{2,}|(?=\n- )", normalized_text)
            for sent in raw_sentences:
                clean = re.sub(r"\s+", " ", sent).strip(" -\t")
                if len(clean) < 28:
                    continue
                norm_key = clean.lower()
                if norm_key in seen_sentences:
                    continue
                seen_sentences.add(norm_key)

                s_tokens = set(self._tokenize(clean))
                if not s_tokens:
                    continue
                overlap = len(q_tokens & s_tokens) / max(len(q_tokens), 1)
                # Combine sentence query overlap with chunk semantic retrieval score
                combined_score = (0.70 * overlap) + (0.30 * max(item.score, 0.0))
                candidates.append((combined_score, cite_idx, clean))

        if not candidates or max(c[0] for c in candidates) < 0.16:
            return "I could not find enough information in the provided documents to answer this question."

        candidates.sort(key=lambda x: x[0], reverse=True)
        selected = [c for c in candidates[:4] if c[0] >= 0.16]
        if not selected:
            return "I could not find enough information in the provided documents to answer this question."
        lines = [f"- {sent} [{cite_idx}]" for _, cite_idx, sent in selected]
        return "Based on the retrieved documents:\n" + "\n".join(lines)


class OpenAILLMProvider(LLMProvider):
    """OpenAI Chat Completions provider via HTTPS REST."""

    provider_name = "openai"

    def __init__(self, api_key: str, model: str = "gpt-4o-mini") -> None:
        if not api_key:
            raise ValueError("OPENAI_API_KEY is required when LLM_PROVIDER=openai")
        self.api_key = api_key
        self.model = model

    def _chat(self, messages: List[Dict[str, str]], temperature: float = 0.1) -> str:
        resp = requests.post(
            "https://api.openai.com/v1/chat/completions",
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            },
            json={
                "model": self.model,
                "messages": messages,
                "temperature": temperature,
            },
            timeout=60,
        )
        resp.raise_for_status()
        return resp.json()["choices"][0]["message"]["content"].strip()

    def generate(
        self,
        question: str,
        retrieved: List[RetrievedChunk],
        history: Optional[List[Dict[str, str]]] = None,
    ) -> str:
        context_block = format_context_block(retrieved)
        messages: List[Dict[str, str]] = [{"role": "system", "content": GROUNDED_SYSTEM_PROMPT}]
        if history:
            for turn in history[-4:]:
                if turn.get("role") in {"user", "assistant"} and turn.get("content"):
                    messages.append({"role": turn["role"], "content": turn["content"]})
        messages.append(
            {
                "role": "user",
                "content": f"Passages:\n{context_block}\n\nQuestion: {question}",
            }
        )
        return self._chat(messages)

    def raw_complete(self, prompt: str) -> str:
        return self._chat([{"role": "user", "content": prompt}], temperature=0.0)


class GeminiLLMProvider(LLMProvider):
    """Google Gemini generateContent provider via HTTPS REST."""

    provider_name = "gemini"

    def __init__(self, api_key: str, model: str = "gemini-2.5-flash") -> None:
        if not api_key:
            raise ValueError("GEMINI_API_KEY is required when LLM_PROVIDER=gemini")
        self.api_key = api_key
        self.model = model

    def raw_complete(self, prompt: str) -> str:
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{self.model}:generateContent"
        resp = requests.post(
            url,
            params={"key": self.api_key},
            json={
                "contents": [{"parts": [{"text": prompt}]}],
                "generationConfig": {"temperature": 0.1},
            },
            timeout=60,
        )
        resp.raise_for_status()
        return resp.json()["candidates"][0]["content"]["parts"][0]["text"].strip()

    def generate(
        self,
        question: str,
        retrieved: List[RetrievedChunk],
        history: Optional[List[Dict[str, str]]] = None,
    ) -> str:
        context_block = format_context_block(retrieved)
        history_text = ""
        if history:
            turns = [f"{t['role']}: {t['content']}" for t in history[-4:] if t.get("content")]
            if turns:
                history_text = "Recent conversation:\n" + "\n".join(turns) + "\n\n"
        prompt = (
            f"{GROUNDED_SYSTEM_PROMPT}\n\n"
            f"{history_text}"
            f"Passages:\n{context_block}\n\n"
            f"Question: {question}"
        )
        return self.raw_complete(prompt)


class OllamaLLMProvider(LLMProvider):
    """Local Ollama chat provider for on-premise / air-gapped deployments."""

    provider_name = "ollama"

    def __init__(self, base_url: str = "http://localhost:11434", model: str = "llama3.1") -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model

    def raw_complete(self, prompt: str) -> str:
        resp = requests.post(
            f"{self.base_url}/api/chat",
            json={
                "model": self.model,
                "messages": [{"role": "user", "content": prompt}],
                "stream": False,
                "options": {"temperature": 0.1},
            },
            timeout=120,
        )
        resp.raise_for_status()
        return resp.json()["message"]["content"].strip()

    def generate(
        self,
        question: str,
        retrieved: List[RetrievedChunk],
        history: Optional[List[Dict[str, str]]] = None,
    ) -> str:
        context_block = format_context_block(retrieved)
        messages: List[Dict[str, str]] = [{"role": "system", "content": GROUNDED_SYSTEM_PROMPT}]
        if history:
            for turn in history[-4:]:
                if turn.get("role") in {"user", "assistant"} and turn.get("content"):
                    messages.append({"role": turn["role"], "content": turn["content"]})
        messages.append(
            {
                "role": "user",
                "content": f"Passages:\n{context_block}\n\nQuestion: {question}",
            }
        )
        resp = requests.post(
            f"{self.base_url}/api/chat",
            json={
                "model": self.model,
                "messages": messages,
                "stream": False,
                "options": {"temperature": 0.1},
            },
            timeout=120,
        )
        resp.raise_for_status()
        return resp.json()["message"]["content"].strip()


def create_llm_provider(config: RAGConfig) -> LLMProvider:
    """Factory returning the configured LLM provider."""
    name = config.llm_provider.lower().strip()
    if name == "local_extractive":
        return LocalExtractiveLLMProvider()
    if name == "openai":
        return OpenAILLMProvider(api_key=config.openai_api_key, model=config.openai_chat_model)
    if name == "gemini":
        return GeminiLLMProvider(api_key=config.gemini_api_key, model=config.gemini_chat_model)
    if name == "ollama":
        return OllamaLLMProvider(base_url=config.ollama_base_url, model=config.ollama_model)
    raise ValueError(f"Unknown LLM_PROVIDER: {config.llm_provider}")
