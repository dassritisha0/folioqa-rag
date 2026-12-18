"""Unit and end-to-end integration tests for the RAG Document Q&A system."""

from pathlib import Path
import sys
import tempfile
import unittest

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR / "src") not in sys.path:
    sys.path.insert(0, str(ROOT_DIR / "src"))

from rag.auth import AuthManager
from rag.config import RAGConfig
from rag.evaluator import RAGEvaluator
from rag.ingestion import load_and_chunk_directory, split_text_with_overlap
from rag.pipeline import RAGPipeline
from rag.sample_generator import generate_sample_documents


class TestRAGSystem(unittest.TestCase):
    """Verifies chunking, PDF ingestion, citations, abstention, auth, and evaluation metrics."""

    def test_auth_signup_login_and_tokens(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            auth = AuthManager(Path(tmp))
            user = auth.signup("Rohan Das", "rohan@example.com", "secret123")
            self.assertEqual(user.email, "rohan@example.com")

            # Duplicate email rejected
            with self.assertRaises(ValueError):
                auth.signup("Other", "ROHAN@example.com", "secret123")

            # Wrong password rejected
            with self.assertRaises(ValueError):
                auth.authenticate("rohan@example.com", "wrongpass")

            # Valid login + session token verification
            authed = auth.authenticate("rohan@example.com", "secret123")
            token = auth.create_session_token(authed)
            resolved = auth.verify_session_token(token)
            self.assertIsNotNone(resolved)
            self.assertEqual(resolved.user_id, user.user_id)
            self.assertIsNone(auth.verify_session_token(token + "tampered"))

    def test_split_text_with_overlap(self) -> None:
        text = "Sentence one is fairly long. " * 25
        chunks = split_text_with_overlap(text, chunk_size=200, chunk_overlap=40)
        self.assertGreater(len(chunks), 2)
        for chunk in chunks:
            self.assertLessEqual(len(chunk), 220)

    def test_end_to_end_pdf_rag_and_evaluation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            docs_dir = tmp_path / "docs"
            index_dir = tmp_path / "index"

            created = generate_sample_documents(docs_dir)
            self.assertEqual(len(created), 3)

            chunks = load_and_chunk_directory(docs_dir, chunk_size=500, chunk_overlap=100)
            self.assertGreaterEqual(len(chunks), 5)

            cfg = RAGConfig(
                embedding_provider="local_tfidf",
                vector_store="numpy",
                llm_provider="local_extractive",
                docs_dir=docs_dir,
                index_dir=index_dir,
                chunk_size=500,
                chunk_overlap=100,
                top_k=4,
                min_similarity_score=0.18,
            )
            pipeline = RAGPipeline(config=cfg)
            ingest_info = pipeline.ingest_directory(docs_dir=docs_dir)
            self.assertEqual(ingest_info["indexed_chunks"], len(chunks))

            # Reload from persisted files to verify persistence
            reloaded = RAGPipeline(config=cfg)
            self.assertEqual(reloaded.vector_store.count(), len(chunks))

            # Answerable question
            resp = reloaded.ask("How many days of annual paid leave do full-time employees receive?")
            self.assertFalse(resp.abstained)
            self.assertIn("24", resp.answer)
            self.assertGreaterEqual(len(resp.citations), 1)
            self.assertEqual(resp.citations[0].source, "hr_remote_work_and_leave_policy.pdf")
            self.assertEqual(resp.citations[0].page, 1)

            # Out-of-scope abstention check
            oos = reloaded.ask("What is served in the office cafeteria on Wednesdays?")
            self.assertTrue(oos.abstained)
            self.assertEqual(oos.citations, [])

            # Evaluation harness check
            evaluator = RAGEvaluator(reloaded)
            report = evaluator.evaluate_dataset(ROOT_DIR / "eval" / "eval_dataset.json")
            summary = report["summary"]
            self.assertGreaterEqual(summary["hit_at_k"], 0.8)
            self.assertGreaterEqual(summary["citation_accuracy"], 0.8)
            self.assertEqual(summary["abstention_accuracy"], 1.0)


if __name__ == "__main__":
    unittest.main()
