"""Document loading and boundary-aware text chunking for PDF, Markdown, TXT, and HTML."""

import hashlib
from pathlib import Path
import re
from typing import Iterable, List, Optional, Tuple

from bs4 import BeautifulSoup
from pypdf import PdfReader

from .models import DocumentChunk


SUPPORTED_EXTENSIONS = {".pdf", ".txt", ".md", ".markdown", ".html", ".htm", ".csv", ".json", ".log", ".rst"}


def _clean_text(text: str) -> str:
    """Normalize whitespace while preserving paragraph breaks."""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _make_chunk_id(source: str, page: Optional[int], chunk_index: int, text: str) -> str:
    """Create a stable deterministic ID for a document chunk."""
    digest = hashlib.sha1(f"{source}|{page}|{chunk_index}|{text[:80]}".encode("utf-8")).hexdigest()[:12]
    safe_source = re.sub(r"[^a-zA-Z0-9_-]", "_", Path(source).stem)[:24]
    page_part = f"p{page}" if page is not None else "p0"
    return f"{safe_source}_{page_part}_c{chunk_index}_{digest}"


def split_text_with_overlap(
    text: str,
    chunk_size: int = 700,
    chunk_overlap: int = 120,
) -> List[str]:
    """Split text into overlapping chunks preferring paragraph and sentence boundaries."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be >= 0 and < chunk_size")

    cleaned = _clean_text(text)
    if not cleaned:
        return []
    if len(cleaned) <= chunk_size:
        return [cleaned]

    chunks: List[str] = []
    start = 0
    length = len(cleaned)

    while start < length:
        end = min(start + chunk_size, length)
        if end < length:
            window = cleaned[start:end]
            # Prefer breaking at paragraph, then sentence end, then space
            break_pos = max(
                window.rfind("\n\n"),
                window.rfind(". "),
                window.rfind("? "),
                window.rfind("! "),
                window.rfind("\n"),
            )
            if break_pos > int(chunk_size * 0.45):
                end = start + break_pos + 1
            else:
                space_pos = window.rfind(" ")
                if space_pos > int(chunk_size * 0.5):
                    end = start + space_pos

        piece = cleaned[start:end].strip()
        if piece:
            chunks.append(piece)

        if end >= length:
            break
        next_start = max(end - chunk_overlap, start + 1)
        start = next_start

    return chunks


def extract_pages_from_file(file_path: Path) -> List[Tuple[Optional[int], str, str]]:
    """Extract (page_number, doc_type, text) tuples from a supported file."""
    ext = file_path.suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise ValueError(f"Unsupported file extension '{ext}' for {file_path.name}")

    if ext == ".pdf":
        reader = PdfReader(str(file_path))
        pages: List[Tuple[Optional[int], str, str]] = []
        for idx, page in enumerate(reader.pages, start=1):
            text = _clean_text(page.extract_text() or "")
            if text:
                pages.append((idx, "pdf", text))
        return pages

    raw = file_path.read_text(encoding="utf-8", errors="ignore")
    if ext in {".html", ".htm"}:
        soup = BeautifulSoup(raw, "html.parser")
        for tag in soup(["script", "style"]):
            tag.decompose()
        text = _clean_text(soup.get_text(separator="\n"))
        return [(1, "html", text)] if text else []

    doc_type = "markdown" if ext in {".md", ".markdown"} else "text"
    text = _clean_text(raw)
    return [(1, doc_type, text)] if text else []


def load_and_chunk_file(
    file_path: Path,
    chunk_size: int = 700,
    chunk_overlap: int = 120,
) -> List[DocumentChunk]:
    """Load a single document and return chunked DocumentChunk records with metadata."""
    pages = extract_pages_from_file(file_path)
    chunks: List[DocumentChunk] = []
    global_idx = 0

    for page_num, doc_type, page_text in pages:
        for piece in split_text_with_overlap(page_text, chunk_size=chunk_size, chunk_overlap=chunk_overlap):
            chunk_id = _make_chunk_id(file_path.name, page_num, global_idx, piece)
            chunks.append(
                DocumentChunk(
                    chunk_id=chunk_id,
                    text=piece,
                    source=file_path.name,
                    page=page_num,
                    chunk_index=global_idx,
                    doc_type=doc_type,
                    metadata={"file_path": str(file_path)},
                )
            )
            global_idx += 1

    return chunks


def load_and_chunk_directory(
    docs_dir: Path,
    chunk_size: int = 700,
    chunk_overlap: int = 120,
    extensions: Optional[Iterable[str]] = None,
) -> List[DocumentChunk]:
    """Recursively load and chunk all supported documents inside a directory."""
    if not docs_dir.exists():
        return []

    allowed = {ext.lower() for ext in (extensions or SUPPORTED_EXTENSIONS)}
    files = sorted(
        p for p in docs_dir.rglob("*") if p.is_file() and p.suffix.lower() in allowed
    )

    all_chunks: List[DocumentChunk] = []
    for file_path in files:
        all_chunks.extend(
            load_and_chunk_file(file_path, chunk_size=chunk_size, chunk_overlap=chunk_overlap)
        )
    return all_chunks
