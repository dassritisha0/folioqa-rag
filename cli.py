"""Command-line interface for the RAG-based Document Q&A System."""

import argparse
import json
from pathlib import Path
import sys

# Ensure `src/` is importable when running `python cli.py` from repo root
ROOT_DIR = Path(__file__).resolve().parent
if str(ROOT_DIR / "src") not in sys.path:
    sys.path.insert(0, str(ROOT_DIR / "src"))

from rag.config import RAGConfig
from rag.evaluator import RAGEvaluator
from rag.pipeline import RAGPipeline
from rag.sample_generator import generate_sample_documents


def cmd_setup_samples(config: RAGConfig) -> None:
    paths = generate_sample_documents(config.docs_dir)
    print(f"Generated {len(paths)} sample documents in {config.docs_dir}:")
    for p in paths:
        print(f"  - {p.name}")


def cmd_ingest(config: RAGConfig, docs_dir: Path) -> None:
    pipeline = RAGPipeline(config=config)
    result = pipeline.ingest_directory(docs_dir=docs_dir, clear_existing=True)
    print(f"Indexed {result['indexed_chunks']} chunks from {result['docs_dir']}")
    for src in result["sources"]:
        print(f"  - {src['source']} ({src['doc_type']}, pages={src['pages']}, chunks={src['chunks']})")


def cmd_ask(config: RAGConfig, question: str) -> None:
    pipeline = RAGPipeline(config=config)
    resp = pipeline.ask(question)
    print("\nAnswer:")
    print(resp.answer)
    print(f"\n[Latency: {resp.latency_ms:.1f} ms | Abstained: {resp.abstained} | Providers: {resp.provider_info}]")
    if resp.citations:
        print("\nSources:")
        for c in resp.citations:
            page_str = f"p.{c.page}" if c.page else "n/a"
            print(f"  [{c.index}] {c.source} ({page_str}, score={c.score:.3f})")
            print(f"      \"{c.excerpt}\"")


def cmd_chat(config: RAGConfig) -> None:
    pipeline = RAGPipeline(config=config)
    stats = pipeline.stats()
    print(f"RAG Chatbot ready | Chunks indexed: {stats['total_chunks']} | Providers: {stats['providers']}")
    print("Type 'exit' or 'quit' to stop.\n")
    history = []
    while True:
        try:
            q = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye!")
            break
        if not q:
            continue
        if q.lower() in {"exit", "quit"}:
            break
        resp = pipeline.ask(q, history=history)
        print(f"\nAssistant:\n{resp.answer}\n")
        if resp.citations:
            cites = ", ".join(
                f"[{c.index}] {c.source} p.{c.page or 1} ({c.score:.2f})" for c in resp.citations
            )
            print(f"Citations: {cites}\n")
        history.append({"role": "user", "content": q})
        history.append({"role": "assistant", "content": resp.answer})


def cmd_evaluate(config: RAGConfig, dataset_path: Path, use_llm_judge: bool) -> None:
    pipeline = RAGPipeline(config=config)
    evaluator = RAGEvaluator(pipeline=pipeline, use_llm_judge=use_llm_judge)
    report = evaluator.evaluate_dataset(dataset_path)
    md = evaluator.to_markdown(report)
    print(md)

    out_json = ROOT_DIR / "eval" / "last_report.json"
    out_md = ROOT_DIR / "eval" / "last_report.md"
    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    out_md.write_text(md, encoding="utf-8")
    print(f"\nSaved reports to {out_json} and {out_md}")


def main() -> None:
    # Allow running `python cli.py` (e.g. VS Code Play button) with no args to launch chat directly
    if len(sys.argv) == 1:
        config = RAGConfig()
        if not any(config.docs_dir.glob("*")):
            cmd_setup_samples(config)
        pipeline = RAGPipeline(config=config)
        if pipeline.vector_store.count() == 0:
            cmd_ingest(config, config.docs_dir)
        cmd_chat(config)
        return

    parser = argparse.ArgumentParser(description="RAG-based Document Q&A System CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("setup-samples", help="Generate sample PDFs and Markdown docs")

    ingest_p = sub.add_parser("ingest", help="Ingest and index documents")
    ingest_p.add_argument("--docs-dir", type=Path, default=None, help="Directory of documents to index")

    ask_p = sub.add_parser("ask", help="Ask a single question")
    ask_p.add_argument("question", type=str, help="Question to ask")

    sub.add_parser("chat", help="Start interactive terminal chat")

    eval_p = sub.add_parser("evaluate", help="Run RAG evaluation benchmark")
    eval_p.add_argument("--dataset", type=Path, default=ROOT_DIR / "eval" / "eval_dataset.json")
    eval_p.add_argument("--llm-judge", action="store_true", help="Enable LLM-as-a-Judge faithfulness scoring")

    args = parser.parse_args()
    config = RAGConfig()

    if args.command == "setup-samples":
        cmd_setup_samples(config)
    elif args.command == "ingest":
        cmd_ingest(config, args.docs_dir or config.docs_dir)
    elif args.command == "ask":
        cmd_ask(config, args.question)
    elif args.command == "chat":
        cmd_chat(config)
    elif args.command == "evaluate":
        cmd_evaluate(config, args.dataset, args.llm_judge)


if __name__ == "__main__":
    main()
