"""Automated evaluation suite: 20-question eval CSV, chunk-size table, and hybrid vs vector test."""

import csv
import shutil
import tempfile
import time
from pathlib import Path

from src.agent import DocumentAssistant
from src.ingest import build_chunks, ingest_documents
from src.retriever import HybridRetriever
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

# 20 test questions: 15 grounded in docs + 5 unanswerable traps
EVAL_CASES: list[dict[str, str]] = [
    # --- 15 Answerable Questions ---
    {"question": "What authentication method is required for production servers and databases?", "expected_source": "security_policy.md"},
    {"question": "How often must external API tokens be rotated and using which tool?", "expected_source": "security_policy.md"},
    {"question": "What encryption standards are enforced at rest and in transit?", "expected_source": "security_policy.md"},
    {"question": "What headers and token expiry apply to Nexus Core REST requests?", "expected_source": "api_architecture.md"},
    {"question": "Compare the rate limits for TIER-100, TIER-200, and TIER-900.", "expected_source": "api_architecture.md"},
    {"question": "How should clients handle HTTP 429 or ERR-RATE-88 errors?", "expected_source": "api_architecture.md"},
    {"question": "How many days per week can employees work remotely and after what probation period?", "expected_source": "hr_remote_work.md"},
    {"question": "How much annual PTO do employees accrue and how many days carry over?", "expected_source": "hr_remote_work.md"},
    {"question": "What is the home office equipment stipend amount and reimbursement deadline?", "expected_source": "hr_remote_work.md"},
    {"question": "What approval code is required for business expenses above $500?", "expected_source": "expense_reimbursement.md"},
    {"question": "What are the nightly hotel rate caps and flight booking lead times?", "expected_source": "expense_reimbursement.md"},
    {"question": "What is the initial response time and escalation path for a SEV-1 outage?", "expected_source": "support_sla.md"},
    {"question": "What is the response SLA for SEV-2 and SEV-3 support tickets?", "expected_source": "support_sla.md"},
    {"question": "When are standard production deployments scheduled and what code overrides a Friday freeze?", "expected_source": "deployment_runbook.md"},
    {"question": "What error rate or latency threshold triggers an automatic ArgoCD canary rollback?", "expected_source": "deployment_runbook.md"},
    # --- 5 Unanswerable Questions (Expected: Refusal) ---
    {"question": "What is the company policy on bringing pet parrots into the office?", "expected_source": "UNANSWERABLE"},
    {"question": "How many days of paternity leave are granted in Malaysia?", "expected_source": "UNANSWERABLE"},
    {"question": "What is the default PostgreSQL port configured in Docker Compose?", "expected_source": "UNANSWERABLE"},
    {"question": "Who is the current Chief Financial Officer of Nexus Core?", "expected_source": "UNANSWERABLE"},
    {"question": "Does the corporate travel policy cover business class upgrades for flights over 8 hours?", "expected_source": "UNANSWERABLE"},
]

EXACT_CODE_QUERIES: list[tuple[str, str]] = [
    ("ERR-RATE-88", "api_architecture.md"),
    ("OPS-HOTFIX-9", "deployment_runbook.md"),
    ("FIN-DIR-500", "expense_reimbursement.md"),
    ("SEC-901-A", "security_policy.md"),
    ("INC-CRITICAL", "support_sla.md"),
]


def run_chunk_size_benchmark() -> list[dict[str, str | int | float]]:
    """Measure retrieval recall@3 and token overhead across 3 chunk configurations."""
    configs = [
        (250, 50),
        (500, 100),
        (1000, 150),
    ]
    answerable = [c for c in EVAL_CASES if c["expected_source"] != "UNANSWERABLE"]
    rows: list[dict[str, str | int | float]] = []

    for chunk_size, overlap in configs:
        tmp_dir = tempfile.mkdtemp(prefix=f"chroma_eval_{chunk_size}_")
        try:
            num_chunks = ingest_documents(
                docs_dir="data/docs",
                chroma_dir=tmp_dir,
                collection_name="bench",
                chunk_size=chunk_size,
                chunk_overlap=overlap,
                reset=True,
            )
            retriever = HybridRetriever(chroma_dir=tmp_dir, collection_name="bench")
            hits_at_3 = 0
            total_chars_retrieved = 0

            for case in answerable:
                results = retriever.search(case["question"], top_k=3, mode="hybrid")
                sources = [r.source_file for r in results]
                if case["expected_source"] in sources:
                    hits_at_3 += 1
                total_chars_retrieved += sum(len(r.text) for r in results)

            recall_pct = round((hits_at_3 / len(answerable)) * 100, 1)
            avg_tokens = round((total_chars_retrieved / len(answerable)) / 4)
            rows.append(
                {
                    "chunk_size": chunk_size,
                    "overlap": overlap,
                    "total_chunks": num_chunks,
                    "recall_at_3_pct": recall_pct,
                    "avg_context_tokens": avg_tokens,
                }
            )
        finally:
            shutil.rmtree(tmp_dir, ignore_errors=True)

    return rows


def run_hybrid_vs_vector_comparison() -> dict[str, float]:
    """Compare Top-1 exact match accuracy on rare codes between Vector-only and Hybrid search."""
    retriever = HybridRetriever()
    vec_top1 = 0
    hyb_top1 = 0

    for code, expected_doc in EXACT_CODE_QUERIES:
        v_hits = retriever.search(code, top_k=1, mode="vector")
        h_hits = retriever.search(code, top_k=1, mode="hybrid")
        if v_hits and v_hits[0].source_file == expected_doc:
            vec_top1 += 1
        if h_hits and h_hits[0].source_file == expected_doc:
            hyb_top1 += 1

    total = len(EXACT_CODE_QUERIES)
    return {
        "total_codes": total,
        "vector_top1_pct": round((vec_top1 / total) * 100, 1),
        "hybrid_top1_pct": round((hyb_top1 / total) * 100, 1),
    }


def run_20_question_eval(csv_path: str = "eval/questions.csv", delay_sec: float = 4.5) -> tuple[int, int]:
    """Run all 20 questions through DocumentAssistant and write results to eval/questions.csv."""
    Path(csv_path).parent.mkdir(parents=True, exist_ok=True)
    passed = 0

    with open(csv_path, mode="w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["question", "expected_source", "result"])
        writer.writeheader()

        for idx, case in enumerate(EVAL_CASES, start=1):
            # Fresh session per question to avoid cross-question history bleed
            assistant = DocumentAssistant(user_id="eval_runner", retrieval_mode="hybrid")
            res = assistant.ask(case["question"])

            expected = case["expected_source"]
            if expected == "UNANSWERABLE":
                ok = res.refused
                status_tag = "PASS (Refused)" if ok else "FAIL (Hallucinated)"
            else:
                cited_sources = [c.split(",")[0].strip() for c in res.citations]
                ok = (not res.refused) and (expected in cited_sources)
                status_tag = f"PASS ({', '.join(res.citations)})" if ok else f"FAIL (Got: {res.citations})"

            if ok:
                passed += 1

            short_ans = res.answer.replace("\n", " ")[:140]
            result_cell = f"{status_tag} | {short_ans}"
            writer.writerow(
                {
                    "question": case["question"],
                    "expected_source": expected,
                    "result": result_cell,
                }
            )
            print(f"[{idx:02d}/20] {status_tag} -> {case['question'][:55]}...")
            if idx < len(EVAL_CASES):
                time.sleep(delay_sec)

    return passed, len(EVAL_CASES)


def main() -> None:
    print("=== 1. Chunk-Size Comparison Benchmark ===")
    chunk_rows = run_chunk_size_benchmark()
    print("| Chunk Size | Overlap | Total Chunks | Recall@3 | Avg Context Tokens |")
    print("| :--- | :--- | :--- | :--- | :--- |")
    for r in chunk_rows:
        print(
            f"| {r['chunk_size']} chars | {r['overlap']} chars | {r['total_chunks']} | "
            f"{r['recall_at_3_pct']}% | ~{r['avg_context_tokens']} tokens |"
        )

    print("\n=== 2. Bonus: Hybrid vs Vector Search on Exact Codes ===")
    comp = run_hybrid_vs_vector_comparison()
    print(
        f"Exact-Code Top-1 Accuracy ({comp['total_codes']} codes): "
        f"Vector-Only = {comp['vector_top1_pct']}% vs. Hybrid (BM25 + Vector) = {comp['hybrid_top1_pct']}%"
    )

    print("\n=== 3. Running 20-Question End-to-End Evaluation ===")
    passed, total = run_20_question_eval()
    print(f"\nFinal Score: {passed}/{total} ({round((passed / total) * 100, 1)}%) saved to eval/questions.csv")


if __name__ == "__main__":
    main()