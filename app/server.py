"""FastAPI backend serving per-user authenticated RAG Document Q&A and evaluation."""

import base64
from dataclasses import replace
import os
from pathlib import Path
import re
import sys
import threading
from typing import Any, Dict, List, Optional

from fastapi import Cookie, Depends, FastAPI, Header, HTTPException, Response
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR / "src") not in sys.path:
    sys.path.insert(0, str(ROOT_DIR / "src"))

from rag.auth import SESSION_TTL_SECONDS, AuthManager, UserProfile
from rag.config import RAGConfig
from rag.evaluator import RAGEvaluator
from rag.ingestion import SUPPORTED_EXTENSIONS
from rag.pipeline import RAGPipeline
from rag.sample_generator import generate_sample_documents

STATIC_DIR = Path(__file__).resolve().parent / "static"
EVAL_DATASET_PATH = ROOT_DIR / "eval" / "eval_dataset.json"
SESSION_COOKIE_NAME = "folioqa_session"

base_config = RAGConfig()
auth_manager = AuthManager(ROOT_DIR / "storage")
user_pipelines: Dict[str, RAGPipeline] = {}
pipeline_lock = threading.RLock()

app = FastAPI(
    title="FolioQA — Document Q&A System",
    description="Per-user authenticated RAG chatbot with source citations and automated evaluation.",
    version="1.1.0",
)


class SignupRequest(BaseModel):
    name: str = Field(..., min_length=1, max_length=80)
    email: str = Field(..., min_length=3, max_length=160)
    password: str = Field(..., min_length=1, max_length=128)


class LoginRequest(BaseModel):
    email: str = Field(..., min_length=3, max_length=160)
    password: str = Field(..., min_length=1, max_length=128)


class AskRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=2000)
    top_k: Optional[int] = Field(default=None, ge=1, le=12)
    history: Optional[List[Dict[str, str]]] = None


class UploadRequest(BaseModel):
    filename: str = Field(..., min_length=1, max_length=255)
    content_base64: str = Field(..., min_length=1)


class AddTextRequest(BaseModel):
    title: str = Field(..., min_length=1, max_length=120)
    content: str = Field(..., min_length=1, max_length=500000)


class EvaluateRequest(BaseModel):
    use_llm_judge: bool = False


def _set_session_cookie(response: Response, token: str) -> None:
    response.set_cookie(
        key=SESSION_COOKIE_NAME,
        value=token,
        httponly=True,
        samesite="lax",
        max_age=SESSION_TTL_SECONDS,
        path="/",
    )


def get_current_user(
    session_cookie: Optional[str] = Cookie(default=None, alias=SESSION_COOKIE_NAME),
    authorization: Optional[str] = Header(default=None),
) -> UserProfile:
    """Resolve the signed-in user from HttpOnly session cookie or Bearer token."""
    token = session_cookie
    if not token and authorization and authorization.lower().startswith("bearer "):
        token = authorization.split(" ", 1)[1].strip()
    user = auth_manager.verify_session_token(token or "")
    if not user:
        raise HTTPException(status_code=401, detail="Authentication required. Please sign in.")
    return user


def _get_user_pipeline(user: UserProfile) -> RAGPipeline:
    """Return an isolated RAGPipeline scoped strictly to the authenticated user."""
    with pipeline_lock:
        if user.user_id in user_pipelines:
            return user_pipelines[user.user_id]

        ws_root = ROOT_DIR / "storage" / "workspaces" / user.user_id
        user_cfg = replace(
            base_config,
            docs_dir=ws_root / "docs",
            index_dir=ws_root / "index",
        )
        user_cfg.ensure_dirs()
        pipe = RAGPipeline(config=user_cfg)

        marker = user_cfg.index_dir / ".bootstrapped"
        if not marker.exists() and not any(user_cfg.docs_dir.glob("*")):
            generate_sample_documents(user_cfg.docs_dir)
            pipe.ingest_directory(user_cfg.docs_dir, clear_existing=True)
        marker.touch(exist_ok=True)

        user_pipelines[user.user_id] = pipe
        return pipe


@app.get("/", include_in_schema=False)
def serve_ui() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/health")
def health_check() -> Dict[str, Any]:
    return {"status": "ok"}


@app.post("/api/auth/signup")
def auth_signup(payload: SignupRequest, response: Response) -> Dict[str, Any]:
    try:
        user = auth_manager.signup(payload.name, payload.email, payload.password)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    token = auth_manager.create_session_token(user)
    _set_session_cookie(response, token)
    _get_user_pipeline(user)
    return {"user": user.to_dict(), "token": token}


@app.post("/api/auth/login")
def auth_login(payload: LoginRequest, response: Response) -> Dict[str, Any]:
    try:
        user = auth_manager.authenticate(payload.email, payload.password)
    except ValueError as exc:
        raise HTTPException(status_code=401, detail=str(exc)) from exc
    token = auth_manager.create_session_token(user)
    _set_session_cookie(response, token)
    _get_user_pipeline(user)
    return {"user": user.to_dict(), "token": token}


@app.post("/api/auth/demo")
def auth_demo(response: Response) -> Dict[str, Any]:
    user = auth_manager.get_or_create_demo_user()
    token = auth_manager.create_session_token(user)
    _set_session_cookie(response, token)
    _get_user_pipeline(user)
    return {"user": user.to_dict(), "token": token}


@app.post("/api/auth/logout")
def auth_logout(response: Response) -> Dict[str, str]:
    response.delete_cookie(key=SESSION_COOKIE_NAME, path="/")
    return {"status": "logged_out"}


@app.get("/api/auth/me")
def auth_me(user: UserProfile = Depends(get_current_user)) -> Dict[str, Any]:
    return {"user": user.to_dict()}


@app.get("/api/stats")
def get_stats(user: UserProfile = Depends(get_current_user)) -> Dict[str, Any]:
    with pipeline_lock:
        pipe = _get_user_pipeline(user)
        return pipe.stats()


@app.post("/api/setup-samples")
def setup_samples(user: UserProfile = Depends(get_current_user)) -> Dict[str, Any]:
    with pipeline_lock:
        pipe = _get_user_pipeline(user)
        paths = generate_sample_documents(pipe.config.docs_dir)
        ingest_res = pipe.ingest_directory(pipe.config.docs_dir, clear_existing=True)
        return {
            "generated_files": [p.name for p in paths],
            **ingest_res,
        }


@app.post("/api/ingest")
def ingest_docs(user: UserProfile = Depends(get_current_user)) -> Dict[str, Any]:
    with pipeline_lock:
        pipe = _get_user_pipeline(user)
        return pipe.ingest_directory(pipe.config.docs_dir, clear_existing=True)


@app.post("/api/upload")
def upload_document(payload: UploadRequest, user: UserProfile = Depends(get_current_user)) -> Dict[str, Any]:
    safe_name = re.sub(r"[^a-zA-Z0-9._-]", "_", Path(payload.filename).name)
    ext = Path(safe_name).suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type '{ext}'. Allowed: {sorted(SUPPORTED_EXTENSIONS)}",
        )
    try:
        raw_bytes = base64.b64decode(payload.content_base64, validate=True)
    except Exception as exc:
        raise HTTPException(status_code=400, detail="Invalid base64 file payload") from exc

    if len(raw_bytes) > 15 * 1024 * 1024:
        raise HTTPException(status_code=413, detail="File exceeds 15 MB upload limit")

    with pipeline_lock:
        pipe = _get_user_pipeline(user)
        dest = pipe.config.docs_dir / safe_name
        dest.write_bytes(raw_bytes)
        try:
            result = pipe.ingest_file(dest)
        except Exception as exc:
            if dest.exists():
                dest.unlink()
            raise HTTPException(
                status_code=400,
                detail=f"Could not process '{safe_name}': {exc}",
            ) from exc
        if result.get("indexed_chunks", 0) == 0:
            if dest.exists():
                dest.unlink()
            raise HTTPException(
                status_code=400,
                detail=(
                    f"No readable text found in '{safe_name}'. "
                    "If this is a scanned/image-only PDF, please run OCR first."
                ),
            )
        return {"uploaded": safe_name, **result}


@app.post("/api/add-text")
def add_text_document(payload: AddTextRequest, user: UserProfile = Depends(get_current_user)) -> Dict[str, Any]:
    safe_title = re.sub(r"[^a-zA-Z0-9._-]", "_", payload.title.strip()) or "pasted_note"
    if not safe_title.lower().endswith((".txt", ".md")):
        safe_title += ".txt"
    with pipeline_lock:
        pipe = _get_user_pipeline(user)
        dest = pipe.config.docs_dir / safe_title
        dest.write_text(payload.content, encoding="utf-8")
        try:
            result = pipe.ingest_file(dest)
        except Exception as exc:
            if dest.exists():
                dest.unlink()
            raise HTTPException(status_code=400, detail=f"Could not index text: {exc}") from exc
        if result.get("indexed_chunks", 0) == 0:
            if dest.exists():
                dest.unlink()
            raise HTTPException(status_code=400, detail="Pasted text had no readable content.")
        return {"uploaded": safe_title, **result}


@app.delete("/api/documents/{filename}")
def delete_document(filename: str, user: UserProfile = Depends(get_current_user)) -> Dict[str, Any]:
    raw_name = Path(filename).name
    safe_name = re.sub(r"[^a-zA-Z0-9._-]", "_", raw_name)
    with pipeline_lock:
        pipe = _get_user_pipeline(user)
        docs_root = pipe.config.docs_dir.resolve()
        for candidate_name in (raw_name, safe_name):
            target = (pipe.config.docs_dir / candidate_name).resolve()
            if target.parent == docs_root and target.exists() and target.is_file():
                target.unlink()
                break
        return pipe.ingest_directory(pipe.config.docs_dir, clear_existing=True)


@app.post("/api/clear")
def clear_documents(user: UserProfile = Depends(get_current_user)) -> Dict[str, Any]:
    with pipeline_lock:
        pipe = _get_user_pipeline(user)
        for item in pipe.config.docs_dir.glob("*"):
            if item.is_file():
                item.unlink()
        pipe.vector_store.clear()
        return {"total_chunks": 0, "sources": []}


@app.post("/api/ask")
def ask_question(payload: AskRequest, user: UserProfile = Depends(get_current_user)) -> Dict[str, Any]:
    with pipeline_lock:
        pipe = _get_user_pipeline(user)
        resp = pipe.ask(
            question=payload.question.strip(),
            top_k=payload.top_k,
            history=payload.history,
        )
        return resp.to_dict()


@app.post("/api/evaluate")
def run_evaluation(
    payload: EvaluateRequest = EvaluateRequest(),
    user: UserProfile = Depends(get_current_user),
) -> Dict[str, Any]:
    if not EVAL_DATASET_PATH.exists():
        raise HTTPException(status_code=404, detail="Evaluation dataset not found")
    with pipeline_lock:
        pipe = _get_user_pipeline(user)
        evaluator = RAGEvaluator(pipeline=pipe, use_llm_judge=payload.use_llm_judge)
        return evaluator.evaluate_dataset(EVAL_DATASET_PATH)


if __name__ == "__main__":
    import uvicorn
    import webbrowser

    host = os.getenv("HOST", "127.0.0.1")
    port = int(os.getenv("PORT", "8000"))
    url = f"http://{host}:{port}"
    print(f"Starting FolioQA Web App -> Open {url} in your browser", flush=True)
    if not os.getenv("RENDER") and os.getenv("AUTO_OPEN_BROWSER", "1") == "1":
        threading.Timer(1.2, lambda: webbrowser.open(url)).start()
    try:
        uvicorn.run(app, host=host, port=port, log_level="info")
    except KeyboardInterrupt:
        print("\nServer stopped.")
