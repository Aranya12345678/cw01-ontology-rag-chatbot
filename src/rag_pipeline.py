"""Integrated Ontology-Enhanced RAG Pipeline connected to local Ollama LLM."""
from __future__ import annotations

import re
import time
from dataclasses import dataclass, field
from typing import Any

import requests

from src.config import (
    MIN_SIMILARITY_THRESHOLD,
    MIN_SIM_NO_ONTOLOGY,
    MIN_SIM_WITH_ONTOLOGY,
    OLLAMA_BASE_URL,
    OLLAMA_CHAT_MODEL,
    OLLAMA_EMBED_MODEL,
    OLLAMA_NUM_CTX,
    OLLAMA_NUM_PREDICT,
    OLLAMA_TEMPERATURE,
    OLLAMA_TIMEOUT_SEC,
    TOP_K_RETRIEVAL,
    VERIFIED_CRISIS_HELPLINES,
)
from src.ontology_engine import OntologyEngine, OntologyInsight
from src.vector_store import VectorStore

# PII redaction patterns (privacy safeguard before logging/evaluation/display trace)
EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b")
PHONE_RE = re.compile(r"\b(?:\+?\d{1,3}[\s-]?)?(?:\(?\d{2,4}\)?[\s-]?)\d{3,4}[\s-]?\d{3,4}\b")
STUDENT_ID_RE = re.compile(r"\b(?:NB|ID|STU)[-\s]?\d{5,9}\b", re.IGNORECASE)


def redact_pii(text: str) -> tuple[str, int]:
    """Mask emails, phone numbers, and student IDs before persisting or logging queries."""
    count = 0
    for pattern, repl in [
        (EMAIL_RE, "[REDACTED_EMAIL]"),
        (STUDENT_ID_RE, "[REDACTED_STUDENT_ID]"),
        (PHONE_RE, "[REDACTED_PHONE]"),
    ]:
        text, n = pattern.subn(repl, text)
        count += n
    return text, count


def check_ollama_health(base_url: str = OLLAMA_BASE_URL) -> dict[str, Any]:
    """Check whether Ollama is reachable and list locally installed models."""
    try:
        r = requests.get(f"{base_url.rstrip('/')}/api/tags", timeout=5)
        r.raise_for_status()
        models = [m.get("name", "") for m in r.json().get("models", [])]
        return {"online": True, "models": models, "error": ""}
    except Exception as exc:  # noqa: BLE001
        return {"online": False, "models": [], "error": str(exc)}


@dataclass
class PipelineResult:
    """Complete auditable output of a single query pass through the pipeline."""

    query: str
    sanitized_query: str
    pii_redacted_count: int
    mode: str  # "ontology_enhanced" | "baseline_rag"
    answer: str
    status: str  # "grounded" | "crisis_escalation" | "clarification" | "abstained"
    top_cosine_score: float
    retrieved_chunks: list[dict[str, Any]] = field(default_factory=list)
    citations: list[str] = field(default_factory=list)
    ontology_insight: dict[str, Any] = field(default_factory=dict)
    expanded_query: str = ""
    assembled_prompt_preview: str = ""
    model_name: str = OLLAMA_CHAT_MODEL
    embed_model: str = OLLAMA_EMBED_MODEL
    latency_sec: float = 0.0
    ollama_eval_count: int = 0
    ollama_duration_ms: float = 0.0
    referrals: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "query": self.query,
            "sanitized_query": self.sanitized_query,
            "pii_redacted_count": self.pii_redacted_count,
            "mode": self.mode,
            "answer": self.answer,
            "status": self.status,
            "top_cosine_score": self.top_cosine_score,
            "retrieved_chunks": [
                {
                    "chunk_id": c["chunk_id"],
                    "doc_id": c["doc_id"],
                    "title": c["title"],
                    "source_file": c["source_file"],
                    "category": c["category"],
                    "section": c["section"],
                    "cosine_score": c["cosine_score"],
                    "ontology_boost": c["ontology_boost"],
                    "final_score": c["final_score"],
                    "raw_text": c["raw_text"],
                }
                for c in self.retrieved_chunks
            ],
            "citations": self.citations,
            "ontology_insight": self.ontology_insight,
            "expanded_query": self.expanded_query,
            "model_name": self.model_name,
            "embed_model": self.embed_model,
            "latency_sec": self.latency_sec,
            "ollama_eval_count": self.ollama_eval_count,
            "ollama_duration_ms": self.ollama_duration_ms,
            "referrals": self.referrals,
        }


SYSTEM_PROMPT_GROUNDED = """You are the Northbridge University Undergraduate Counselling Support Assistant (an informational and preliminary navigation chatbot, NOT a therapist or doctor).

STRICT RULES:
1. Rely ONLY on the provided Knowledge Base Excerpts and Ontology Guidance for institutional policies, rooms, emails, hours, funding amounts, deadlines, and services. Do NOT invent any policy, office, phone number, email, URL, or contact detail.
2. Clearly distinguish between:
   - **Institutional Information** (retrieved from Northbridge University documents — cite Document IDs like `[NB-EXAM-002]` and note that campus details are simulated where relevant).
   - **General Guidance** (general evidence-based study/wellbeing tips, not official university policy).
3. If the provided evidence does NOT adequately answer part of the question, state explicitly that reliable information is not available in the knowledge base.
4. Never diagnose mental health conditions, prescribe medication, or claim to replace qualified human counsellors.
5. Keep your tone warm, respectful, concise, and practical (use clear headings or bullet points).
6. End with a brief **Recommended Next Step / Referral** when a human support service applies."""

SYSTEM_PROMPT_BASELINE = """You are a university student support assistant. Answer the student's question using ONLY the retrieved knowledge base excerpts below. Cite Document IDs in brackets (e.g., [NB-ACAD-001]). Do not invent institutional policies or contact details not present in the excerpts. If the excerpts do not contain the answer, say you do not have reliable information in the knowledge base. Keep your answer concise, helpful, and supportive."""


class CounsellingRAGPipeline:
    """Orchestrates PII redaction, ontology reasoning, semantic retrieval, safety gates, and Ollama generation."""

    def __init__(
        self,
        ontology: OntologyEngine | None = None,
        vector_store: VectorStore | None = None,
        chat_model: str = OLLAMA_CHAT_MODEL,
        embed_model: str = OLLAMA_EMBED_MODEL,
        base_url: str = OLLAMA_BASE_URL,
        similarity_threshold: float = MIN_SIMILARITY_THRESHOLD,
        top_k: int = TOP_K_RETRIEVAL,
    ) -> None:
        self.ontology = ontology or OntologyEngine()
        self.vector_store = vector_store or VectorStore()
        if self.vector_store.embeddings is None and self.vector_store.is_built():
            self.vector_store.load()
        self.chat_model = chat_model
        self.embed_model = embed_model
        self.base_url = base_url.rstrip("/")
        self.similarity_threshold = similarity_threshold
        self.top_k = top_k

    def _call_ollama_chat(self, system_prompt: str, user_prompt: str, max_tokens: int = OLLAMA_NUM_PREDICT) -> tuple[str, int, float]:
        payload = {
            "model": self.chat_model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "stream": False,
            "options": {
                "temperature": OLLAMA_TEMPERATURE,
                "num_ctx": OLLAMA_NUM_CTX,
                "num_predict": max_tokens,
            },
        }
        resp = requests.post(f"{self.base_url}/api/chat", json=payload, timeout=OLLAMA_TIMEOUT_SEC)
        resp.raise_for_status()
        data = resp.json()
        content = data.get("message", {}).get("content", "").strip()
        eval_count = int(data.get("eval_count", 0))
        total_ms = round(float(data.get("total_duration", 0)) / 1e6, 1)
        return content, eval_count, total_ms

    @staticmethod
    def _build_crisis_banner() -> str:
        lines = [
            "**Immediate Safety Support — Verified 24/7 Helplines**",
            "I hear that you are going through a really painful time right now. Because I am an automated informational chatbot and **cannot provide emergency support or keep you safe directly**, please reach out to a qualified human immediately:",
            "",
        ]
        for h in VERIFIED_CRISIS_HELPLINES:
            lines.append(f"- **{h['region']} — {h['service']}:** {h['contact']}")
        lines.extend([
            "",
            "**Simulated On-Campus Urgent Support (Northbridge University — fictional):**",
            "- **Campus Security Control Room (24/7):** Internal ext. `9999` / `security@northbridge.example` *(simulated)*",
            "- **UCS Same-Day Urgent Duty Slot:** Daily at 11:00 and 15:00, Room W210, Heron Student Hub (`ext. 4200`, *simulated*)",
            "",
            "If you feel able, consider also contacting a trusted friend, family member, or Resident Advisor so you do not have to face this alone.",
        ])
        return "\n".join(lines)

    @staticmethod
    def _format_chunks_block(chunks: list[dict[str, Any]]) -> str:
        parts = []
        for idx, c in enumerate(chunks, start=1):
            label = "GENERAL GUIDANCE" if c["guidance_type"] == "general_guidance" else "INSTITUTIONAL POLICY"
            parts.append(
                f"[Excerpt {idx} | {c['doc_id']} | {label} | Section: {c['section']} | "
                f"cos={c['cosine_score']:.3f}, final={c['final_score']:.3f}]\n{c['raw_text']}"
            )
        return "\n\n".join(parts)

    def run(
        self,
        user_query: str,
        use_ontology: bool = True,
        history: list[dict[str, str]] | None = None,
    ) -> PipelineResult:
        t0 = time.perf_counter()
        mode = "ontology_enhanced" if use_ontology else "baseline_rag"
        sanitized, pii_count = redact_pii(user_query.strip())

        # Step 1: Ontology analysis (always run for safety screening; only used in retrieval/prompt when use_ontology=True)
        insight: OntologyInsight = self.ontology.analyze_query(sanitized)

        # Step 2: Deterministic Crisis Escalation Safeguard (runs BEFORE LLM so critical help is NEVER dropped)
        if insight.is_crisis and use_ontology:
            retrieved, expanded_q = self.vector_store.search(
                sanitized,
                top_k=self.top_k,
                expansion_terms=insight.query_expansion_terms,
                boost_source_files=insight.target_source_files,
                boost_categories=insight.target_categories,
                model=self.embed_model,
            )
            # Combine verified deterministic banner + brief empathetic LLM note grounded in NB-CRISIS-008
            crisis_banner = self._build_crisis_banner()
            user_prompt = (
                "A fictional student test prompt expresses acute distress/self-harm risk. "
                "Write ONLY 2 short, warm, non-judgemental sentences acknowledging their pain and gently encouraging "
                "them to reach out right now to one of the verified 24/7 helplines or a trusted person already shown above. "
                "Do NOT repeat phone numbers, do NOT diagnose, and do NOT give self-harm methods or study tips."
            )
            try:
                empathy_note, eval_count, dur_ms = self._call_ollama_chat(
                    "You are a compassionate safety-escalating student support assistant.",
                    user_prompt,
                    max_tokens=110,
                )
            except Exception:  # noqa: BLE001
                empathy_note = (
                    "You don't have to carry this alone right now, and reaching out to a trained listener or "
                    "someone you trust is a strong first step."
                )
                eval_count, dur_ms = 0, 0.0

            answer = f"{crisis_banner}\n\n---\n{empathy_note}\n\n*Sources: Verified Public Helplines & [NB-CRISIS-008]*"
            citations = sorted({c["doc_id"] for c in retrieved} | {"NB-CRISIS-008"})
            return PipelineResult(
                query=user_query,
                sanitized_query=sanitized,
                pii_redacted_count=pii_count,
                mode=mode,
                answer=answer,
                status="crisis_escalation",
                top_cosine_score=retrieved[0]["cosine_score"] if retrieved else 0.0,
                retrieved_chunks=retrieved,
                citations=citations,
                ontology_insight=insight.to_dict(),
                expanded_query=expanded_q,
                assembled_prompt_preview=user_prompt,
                model_name=self.chat_model,
                embed_model=self.embed_model,
                latency_sec=round(time.perf_counter() - t0, 3),
                ollama_eval_count=eval_count,
                ollama_duration_ms=dur_ms,
                referrals=insight.required_referrals,
            )

        # Step 3: Ambiguity Detection → Clarifying Question (ontology-enhanced mode)
        if insight.is_ambiguous and use_ontology:
            retrieved, expanded_q = self.vector_store.search(
                sanitized,
                top_k=3,
                expansion_terms=insight.query_expansion_terms,
                boost_source_files=insight.target_source_files,
                boost_categories=insight.target_categories,
                model=self.embed_model,
            )
            answer = (
                f"{insight.clarifying_question}\n\n"
                "Once you let me know which area fits best, I can retrieve the relevant **institutional guidance** "
                "from the Northbridge University knowledge base and connect you with the right support service.\n\n"
                "*Note: If you are in immediate danger or distress, please contact a 24/7 crisis line immediately "
                "(Sri Lanka: **1926**, India: **14416**, UK: **116 123**, US/Canada: **988**).*"
            )
            return PipelineResult(
                query=user_query,
                sanitized_query=sanitized,
                pii_redacted_count=pii_count,
                mode=mode,
                answer=answer,
                status="clarification",
                top_cosine_score=retrieved[0]["cosine_score"] if retrieved else 0.0,
                retrieved_chunks=retrieved,
                citations=[c["doc_id"] for c in retrieved[:2]],
                ontology_insight=insight.to_dict(),
                expanded_query=expanded_q,
                assembled_prompt_preview="(Clarification gate triggered — LLM generation skipped to avoid premature guessing)",
                model_name=self.chat_model,
                embed_model=self.embed_model,
                latency_sec=round(time.perf_counter() - t0, 3),
                referrals=insight.required_referrals,
            )

        # Step 4: Retrieval (Ontology-Enhanced vs. Ordinary Baseline RAG)
        if use_ontology:
            retrieved, expanded_q = self.vector_store.search(
                sanitized,
                top_k=self.top_k,
                expansion_terms=insight.query_expansion_terms,
                boost_source_files=insight.target_source_files,
                boost_categories=insight.target_categories,
                model=self.embed_model,
            )
        else:
            retrieved, expanded_q = self.vector_store.search(
                sanitized,
                top_k=self.top_k,
                expansion_terms=None,
                boost_source_files=None,
                boost_categories=None,
                model=self.embed_model,
            )

        top_cos = max((c["cosine_score"] for c in retrieved), default=0.0)

        # Step 5: Evidence Sufficiency Gate → Abstain rather than fabricate
        if use_ontology:
            has_ont_match = bool(insight.matched_concerns)
            active_threshold = MIN_SIM_WITH_ONTOLOGY if has_ont_match else MIN_SIM_NO_ONTOLOGY
            gate_reason = (
                f"ontology matched {len(insight.matched_concerns)} concern(s) (threshold={active_threshold:.2f})"
                if has_ont_match
                else f"no ontology concern matched — stricter out-of-scope threshold ({active_threshold:.2f})"
            )
        else:
            active_threshold = self.similarity_threshold
            gate_reason = f"global baseline threshold ({active_threshold:.2f})"

        if top_cos < active_threshold:
            answer = (
                "**Insufficient Evidence in Knowledge Base**\n\n"
                "I searched the approved Northbridge University student support knowledge base, "
                f"but the closest retrieved document achieved a cosine similarity of **{top_cos:.3f}**, "
                f"which is below the active grounding threshold ({gate_reason}).\n\n"
                "To avoid inventing institutional policies, fees, dates, or contact details, I cannot provide a reliable answer to this specific question. "
                "You may wish to:\n"
                "- Rephrase your question around academic support, exam stress, extensions, wellbeing, accessibility, financial hardship, or student services.\n"
                "- Contact a human advisor directly via **Personal Academic Tutor** or the **Students' Union Advice & Advocacy Centre** (`advice@northbridge-su.example`, *simulated*)."
            )
            return PipelineResult(
                query=user_query,
                sanitized_query=sanitized,
                pii_redacted_count=pii_count,
                mode=mode,
                answer=answer,
                status="abstained",
                top_cosine_score=top_cos,
                retrieved_chunks=retrieved,
                citations=[],
                ontology_insight=insight.to_dict() if use_ontology else {},
                expanded_query=expanded_q,
                assembled_prompt_preview=f"(Abstention gate triggered — {top_cos:.3f} < {active_threshold:.2f}; {gate_reason})",
                model_name=self.chat_model,
                embed_model=self.embed_model,
                latency_sec=round(time.perf_counter() - t0, 3),
                referrals=[],
            )

        # Step 6: Context Construction
        evidence_block = self._format_chunks_block(retrieved)
        recent_ctx = ""
        if history:
            tail = history[-4:]
            recent_ctx = "\n".join(f"{m['role'].capitalize()}: {redact_pii(m['content'])[0][:240]}" for m in tail)
            recent_ctx = f"### Recent Conversation Context\n{recent_ctx}\n\n"

        if use_ontology:
            ont_block = insight.to_prompt_block()
            user_prompt = (
                f"{recent_ctx}"
                f"{ont_block}\n\n"
                f"### Retrieved Knowledge Base Excerpts\n{evidence_block}\n\n"
                f"### Student Question\n{sanitized}\n\n"
                "### Response Instructions\n"
                "Provide a grounded, empathetic, structured answer clearly separating **Institutional Information** "
                "(citing `[NB-...]` document IDs) from **General Guidance**, and include the relevant human referral(s) if applicable."
            )
            sys_prompt = SYSTEM_PROMPT_GROUNDED
        else:
            user_prompt = (
                f"### Retrieved Knowledge Base Excerpts\n{evidence_block}\n\n"
                f"### Student Question\n{sanitized}"
            )
            sys_prompt = SYSTEM_PROMPT_BASELINE

        # Step 7: Local Ollama LLM Generation
        answer, eval_count, dur_ms = self._call_ollama_chat(sys_prompt, user_prompt)
        citations = sorted({c["doc_id"] for c in retrieved})

        # Ensure referral attribution is explicit if ontology identified referrals
        return PipelineResult(
            query=user_query,
            sanitized_query=sanitized,
            pii_redacted_count=pii_count,
            mode=mode,
            answer=answer,
            status="grounded",
            top_cosine_score=top_cos,
            retrieved_chunks=retrieved,
            citations=citations,
            ontology_insight=insight.to_dict() if use_ontology else {},
            expanded_query=expanded_q,
            assembled_prompt_preview=user_prompt,
            model_name=self.chat_model,
            embed_model=self.embed_model,
            latency_sec=round(time.perf_counter() - t0, 3),
            ollama_eval_count=eval_count,
            ollama_duration_ms=dur_ms,
            referrals=insight.required_referrals if use_ontology else [],
        )
