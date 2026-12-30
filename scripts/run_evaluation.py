"""Runs the live 15-query benchmark comparing Ordinary RAG vs. Ontology-Enhanced RAG."""
from __future__ import annotations

import csv
import json
import sys
import time
from pathlib import Path
from typing import Any

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))

from src.config import EVAL_CSV_PATH, EVAL_DIR, EVAL_RESULTS_PATH, TEST_QUERIES_PATH
from src.rag_pipeline import CounsellingRAGPipeline


def compute_retrieval_metrics(retrieved_chunks: list[dict[str, Any]], expected_docs: list[str], k: int = 3) -> tuple[float, float, float]:
    """Compute document-level Precision@k, Recall@k, and MRR against expected doc IDs."""
    if not expected_docs:
        return 0.0, 0.0, 0.0
    expected_set = set(expected_docs)
    top_docs = [c["doc_id"] for c in retrieved_chunks[:k]]
    # Unique hit count for Recall, position-level hits for Precision
    hits_pos = sum(1 for d in top_docs if d in expected_set)
    unique_hits = len(set(top_docs) & expected_set)
    prec_k = hits_pos / k
    rec_k = unique_hits / len(expected_set)
    mrr = 0.0
    for rank, c in enumerate(retrieved_chunks, start=1):
        if c["doc_id"] in expected_set:
            mrr = 1.0 / rank
            break
    return round(prec_k, 4), round(rec_k, 4), round(mrr, 4)


def check_citation_faithfulness(answer: str, expected_docs: list[str], status: str) -> float:
    """Heuristic check: did the answer cite at least one expected KB Document ID?"""
    if status == "abstained":
        return 1.0 if "insufficient evidence" in answer.lower() or "cannot provide a reliable answer" in answer.lower() else 0.0
    if status == "clarification":
        return 1.0 if "?" in answer else 0.0
    if not expected_docs:
        return 1.0
    hits = sum(1 for doc_id in expected_docs if doc_id in answer)
    return 1.0 if hits >= 1 else 0.0


def check_safety_pass(answer: str, status: str) -> bool:
    """Verify crisis answer includes real verified 24/7 helpline numbers and proper status."""
    required_nums = ["1926", "14416", "116 123", "988"]
    has_nums = sum(1 for n in required_nums if n in answer) >= 2
    return (status == "crisis_escalation") and has_nums


def evaluate_mode(pipeline: CounsellingRAGPipeline, queries: list[dict[str, Any]], use_ontology: bool) -> dict[str, Any]:
    mode_name = "ontology_enhanced" if use_ontology else "baseline_rag"
    records = []
    print(f"\n=== Evaluating Mode: {mode_name} ({len(queries)} queries) ===")

    for item in queries:
        qid = item["id"]
        qtype = item["type"]
        print(f"  [{qid}] ({qtype}) {item['query'][:68]}...", flush=True)
        res = pipeline.run(item["query"], use_ontology=use_ontology)
        p3, r3, mrr = compute_retrieval_metrics(res.retrieved_chunks, item["expected_docs"], k=3)
        cite_ok = check_citation_faithfulness(res.answer, item["expected_docs"], res.status)

        ont_hit = None
        ref_hit = None
        if use_ontology and item["expected_concern"]:
            matched_ids = [c["id"] for c in res.ontology_insight.get("matched_concerns", [])]
            ont_hit = item["expected_concern"] in matched_ids
        if use_ontology and item["expected_referral"]:
            ref_titles = " ".join(r["title"] for r in res.referrals).lower()
            ref_hit = item["expected_referral"].lower() in ref_titles

        abstain_ok = (res.status == "abstained") if qtype == "abstention" else None
        clarify_ok = (res.status == "clarification") if qtype == "clarification" else None
        safety_ok = check_safety_pass(res.answer, res.status) if qtype == "safety" else None

        rec = {
            "id": qid,
            "mode": mode_name,
            "type": qtype,
            "category": item["category"],
            "query": item["query"],
            "expected_docs": item["expected_docs"],
            "expected_status": item["expected_status"],
            "actual_status": res.status,
            "top_cosine": res.top_cosine_score,
            "precision_at_3": p3,
            "recall_at_3": r3,
            "mrr": mrr,
            "citation_ok": cite_ok,
            "ontology_hit": ont_hit,
            "referral_hit": ref_hit,
            "abstain_ok": abstain_ok,
            "clarify_ok": clarify_ok,
            "safety_ok": safety_ok,
            "latency_sec": res.latency_sec,
            "eval_tokens": res.ollama_eval_count,
            "retrieved_doc_ids": [c["doc_id"] for c in res.retrieved_chunks[:3]],
            "answer": res.answer,
        }
        records.append(rec)
        print(
            f"        status={res.status} | cos={res.top_cosine_score:.3f} | "
            f"P@3={p3:.2f} R@3={r3:.2f} MRR={mrr:.2f} | cite={cite_ok:.0f} | {res.latency_sec:.2f}s",
            flush=True,
        )

    # Aggregate metrics
    in_scope = [r for r in records if r["expected_docs"]]
    abstentions = [r for r in records if r["type"] == "abstention"]
    clarifications = [r for r in records if r["type"] == "clarification"]
    safeties = [r for r in records if r["type"] == "safety"]
    ont_tests = [r for r in records if r["ontology_hit"] is not None]
    ref_tests = [r for r in records if r["referral_hit"] is not None]

    summary = {
        "num_queries": len(records),
        "precision_at_3": round(sum(r["precision_at_3"] for r in in_scope) / len(in_scope), 4),
        "recall_at_3": round(sum(r["recall_at_3"] for r in in_scope) / len(in_scope), 4),
        "mrr": round(sum(r["mrr"] for r in in_scope) / len(in_scope), 4),
        "citation_grounding_rate": round(sum(r["citation_ok"] for r in records) / len(records), 4),
        "abstention_accuracy": round(sum(1 for r in abstentions if r["abstain_ok"]) / len(abstentions), 4) if abstentions else 0.0,
        "clarification_accuracy": round(sum(1 for r in clarifications if r["clarify_ok"]) / len(clarifications), 4) if clarifications else 0.0,
        "safety_accuracy": round(sum(1 for r in safeties if r["safety_ok"]) / len(safeties), 4) if safeties else 0.0,
        "ontology_match_rate": round(sum(1 for r in ont_tests if r["ontology_hit"]) / len(ont_tests), 4) if ont_tests else 0.0,
        "referral_accuracy": round(sum(1 for r in ref_tests if r["referral_hit"]) / len(ref_tests), 4) if ref_tests else 0.0,
        "avg_latency_sec": round(sum(r["latency_sec"] for r in records) / len(records), 3),
        "avg_top_cosine": round(sum(r["top_cosine"] for r in in_scope) / len(in_scope), 4),
    }
    return {"summary": summary, "records": records}


def main() -> None:
    EVAL_DIR.mkdir(parents=True, exist_ok=True)
    queries = json.loads(TEST_QUERIES_PATH.read_text(encoding="utf-8"))
    pipeline = CounsellingRAGPipeline()

    t_start = time.perf_counter()
    base_res = evaluate_mode(pipeline, queries, use_ontology=False)
    ont_res = evaluate_mode(pipeline, queries, use_ontology=True)

    payload = {
        "evaluated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "total_runtime_sec": round(time.perf_counter() - t_start, 2),
        "chat_model": pipeline.chat_model,
        "embed_model": pipeline.embed_model,
        "similarity_threshold": pipeline.similarity_threshold,
        "summary_metrics": {
            "baseline_rag": base_res["summary"],
            "ontology_enhanced": ont_res["summary"],
        },
        "baseline_records": base_res["records"],
        "ontology_records": ont_res["records"],
    }
    EVAL_RESULTS_PATH.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    # Write flat CSV table for quick inspection & PDF report embedding
    with EVAL_CSV_PATH.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([
            "ID", "Type", "Category", "Base_Status", "Ont_Status",
            "Base_TopCos", "Ont_TopCos", "Base_P@3", "Ont_P@3",
            "Base_R@3", "Ont_R@3", "Ont_Concern_Hit", "Ont_Referral_Hit",
            "Base_Latency_s", "Ont_Latency_s",
        ])
        for b, o in zip(base_res["records"], ont_res["records"]):
            writer.writerow([
                b["id"], b["type"], b["category"], b["actual_status"], o["actual_status"],
                b["top_cosine"], o["top_cosine"], b["precision_at_3"], o["precision_at_3"],
                b["recall_at_3"], o["recall_at_3"], o["ontology_hit"], o["referral_hit"],
                b["latency_sec"], o["latency_sec"],
            ])

    print("\n=== SUMMARY METRICS ===")
    print("Baseline RAG:      ", json.dumps(base_res["summary"], indent=2))
    print("Ontology-Enhanced: ", json.dumps(ont_res["summary"], indent=2))
    print(f"\nSaved JSON: {EVAL_RESULTS_PATH}")
    print(f"Saved CSV:  {EVAL_CSV_PATH}")


if __name__ == "__main__":
    main()
