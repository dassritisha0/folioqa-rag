"""Automated RAG evaluation harness measuring retrieval and generation quality."""

import json
from pathlib import Path
import re
from typing import Any, Dict, List, Optional

from .llm import STOPWORDS
from .pipeline import RAGPipeline


def _content_tokens(text: str) -> set:
    tokens = re.findall(r"[a-zA-Z0-9_]+", text.lower())
    return {t for t in tokens if t not in STOPWORDS and len(t) > 1}


def _extract_citation_indices(answer: str) -> List[int]:
    return [int(m) for m in re.findall(r"\[(\d+)\]", answer)]


def _compute_faithfulness(answer: str, context_texts: List[str]) -> float:
    """Measure what fraction of answer content tokens are grounded in retrieved context."""
    # Remove citation markers and boilerplate prefix before scoring
    cleaned = re.sub(r"\[\d+\]", "", answer)
    cleaned = cleaned.replace("Based on the retrieved documents:", "")
    ans_tokens = _content_tokens(cleaned)
    if not ans_tokens:
        return 0.0
    ctx_tokens = set()
    for txt in context_texts:
        ctx_tokens |= _content_tokens(txt)
    return len(ans_tokens & ctx_tokens) / len(ans_tokens)


class RAGEvaluator:
    """Evaluates retrieval (Hit@K, MRR) and generation (Faithfulness, Citations, Abstention)."""

    def __init__(self, pipeline: RAGPipeline, use_llm_judge: bool = False) -> None:
        self.pipeline = pipeline
        self.use_llm_judge = use_llm_judge

    def _llm_judge_faithfulness(self, question: str, answer: str, context: str) -> Optional[float]:
        if not self.use_llm_judge:
            return None
        try:
            prompt = (
                "Score from 0.0 to 1.0 how faithfully the Answer is supported ONLY by the Context.\n"
                "Respond with ONLY a floating point number like 0.95.\n\n"
                f"Question: {question}\nContext:\n{context}\n\nAnswer:\n{answer}"
            )
            raw = self.pipeline.llm.raw_complete(prompt)
            match = re.search(r"(0(\.\d+)?|1(\.0+)?)", raw)
            return float(match.group(1)) if match else None
        except Exception:
            return None

    def evaluate_dataset(self, dataset_path: Path) -> Dict[str, Any]:
        """Run evaluation over a JSON dataset of test cases and return aggregate + per-item metrics."""
        with dataset_path.open("r", encoding="utf-8") as f:
            cases: List[Dict[str, Any]] = json.load(f)

        results: List[Dict[str, Any]] = []
        hit_scores: List[float] = []
        mrr_scores: List[float] = []
        faithfulness_scores: List[float] = []
        keyword_recalls: List[float] = []
        citation_passes: List[float] = []
        abstention_passes: List[float] = []
        latencies: List[float] = []

        for case in cases:
            question = case["question"]
            expected_sources = set(case.get("expected_sources", []))
            expected_keywords = [k.lower() for k in case.get("expected_keywords", [])]
            should_abstain = bool(case.get("should_abstain", False))

            resp = self.pipeline.ask(question)
            latencies.append(resp.latency_ms)

            retrieved_sources = [c.source for c in resp.citations]
            cite_indices = _extract_citation_indices(resp.answer)
            valid_cite_indices = [i for i in cite_indices if 1 <= i <= len(resp.citations)]

            if should_abstain:
                passed_abstain = 1.0 if resp.abstained else 0.0
                abstention_passes.append(passed_abstain)
                results.append(
                    {
                        "id": case.get("id", question[:32]),
                        "question": question,
                        "should_abstain": True,
                        "abstained": resp.abstained,
                        "passed": bool(passed_abstain),
                        "latency_ms": round(resp.latency_ms, 2),
                        "answer": resp.answer,
                    }
                )
                continue

            # Retrieval Hit@K & MRR
            hit = 1.0 if (expected_sources & set(retrieved_sources)) else 0.0
            rr = 0.0
            for rank, src in enumerate(retrieved_sources, start=1):
                if src in expected_sources:
                    rr = 1.0 / rank
                    break
            hit_scores.append(hit)
            mrr_scores.append(rr)

            # Keyword recall
            ans_lower = resp.answer.lower()
            if expected_keywords:
                kw_recall = sum(1 for kw in expected_keywords if kw in ans_lower) / len(expected_keywords)
            else:
                kw_recall = 1.0
            keyword_recalls.append(kw_recall)

            # Citation validity & expected-source coverage
            cited_sources = {resp.citations[i - 1].source for i in valid_cite_indices}
            has_valid_citation = 1.0 if (valid_cite_indices and (not expected_sources or (cited_sources & expected_sources))) else 0.0
            citation_passes.append(has_valid_citation)

            # Faithfulness (groundedness against retrieved chunk texts)
            ctx_texts = [rc.chunk.text for rc in resp.retrieved_chunks]
            faithfulness = _compute_faithfulness(resp.answer, ctx_texts)
            judge_score = self._llm_judge_faithfulness(question, resp.answer, "\n\n".join(ctx_texts))
            if judge_score is not None:
                faithfulness = round((faithfulness + judge_score) / 2.0, 4)
            faithfulness_scores.append(faithfulness)

            results.append(
                {
                    "id": case.get("id", question[:32]),
                    "question": question,
                    "should_abstain": False,
                    "abstained": resp.abstained,
                    "hit_at_k": hit,
                    "reciprocal_rank": round(rr, 4),
                    "keyword_recall": round(kw_recall, 4),
                    "citation_valid": bool(has_valid_citation),
                    "faithfulness": round(faithfulness, 4),
                    "retrieved_sources": retrieved_sources,
                    "latency_ms": round(resp.latency_ms, 2),
                    "answer": resp.answer,
                }
            )

        def _avg(vals: List[float]) -> float:
            return round(sum(vals) / len(vals), 4) if vals else 0.0

        summary = {
            "total_cases": len(cases),
            "answerable_cases": len(hit_scores),
            "abstention_cases": len(abstention_passes),
            "hit_at_k": _avg(hit_scores),
            "mrr": _avg(mrr_scores),
            "avg_keyword_recall": _avg(keyword_recalls),
            "citation_accuracy": _avg(citation_passes),
            "avg_faithfulness": _avg(faithfulness_scores),
            "abstention_accuracy": _avg(abstention_passes),
            "avg_latency_ms": _avg(latencies),
            "providers": self.pipeline.provider_info(),
        }

        return {"summary": summary, "results": results}

    @staticmethod
    def to_markdown(report: Dict[str, Any]) -> str:
        """Render an evaluation report dict as a clean Markdown summary."""
        s = report["summary"]
        lines = [
            "# RAG Evaluation Report",
            "",
            f"- **Providers**: `{s['providers']}`",
            f"- **Total Test Cases**: {s['total_cases']} ({s['answerable_cases']} answerable, {s['abstention_cases']} out-of-scope)",
            f"- **Retrieval Hit@K**: {s['hit_at_k'] * 100:.1f}%",
            f"- **Mean Reciprocal Rank (MRR)**: {s['mrr']:.4f}",
            f"- **Answer Keyword Recall**: {s['avg_keyword_recall'] * 100:.1f}%",
            f"- **Citation Accuracy**: {s['citation_accuracy'] * 100:.1f}%",
            f"- **Context Faithfulness**: {s['avg_faithfulness'] * 100:.1f}%",
            f"- **Abstention Accuracy**: {s['abstention_accuracy'] * 100:.1f}%",
            f"- **Average Latency**: {s['avg_latency_ms']:.1f} ms",
            "",
            "## Per-Question Breakdown",
            "",
            "| ID | Hit@K | MRR | Keyword Recall | Faithfulness | Citations Valid | Latency (ms) |",
            "|---|---|---|---|---|---|---|",
        ]
        for r in report["results"]:
            if r["should_abstain"]:
                status = "PASS (Abstained)" if r["passed"] else "FAIL (Hallucinated)"
                lines.append(f"| {r['id']} | - | - | - | - | {status} | {r['latency_ms']} |")
            else:
                lines.append(
                    f"| {r['id']} | {r['hit_at_k']} | {r['reciprocal_rank']} | "
                    f"{r['keyword_recall']} | {r['faithfulness']} | {r['citation_valid']} | {r['latency_ms']} |"
                )
        return "\n".join(lines)
