"""Streamlit Web Interface for the Northbridge University Ontology-Enhanced RAG Counselling Chatbot."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import networkx as nx
import pandas as pd
import streamlit as st

BASE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE_DIR))

from src.config import (
    ASSETS_DIR,
    CHUNKS_PATH,
    EVAL_CSV_PATH,
    EVAL_RESULTS_PATH,
    META_PATH,
    NB_NS,
    OLLAMA_CHAT_MODEL,
    OLLAMA_EMBED_MODEL,
    ONTOLOGY_OWL,
    ONTOLOGY_TTL,
)
from src.document_processor import process_knowledge_base
from src.ontology_engine import OntologyEngine
from src.rag_pipeline import CounsellingRAGPipeline, check_ollama_health
from src.vector_store import VectorStore

st.set_page_config(
    page_title="Northbridge Counselling Assistant — Ontology + RAG",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Clean, calm, academic styling
st.markdown(
    """
    <style>
    .block-container { padding-top: 1.4rem; padding-bottom: 1.5rem; }
    .disclaimer-box {
        background-color: #EEF4FA;
        color: #0F2942 !important;
        border-left: 4px solid #1E4E79;
        padding: 0.7rem 1rem;
        border-radius: 6px;
        font-size: 0.88rem;
        margin-bottom: 0.9rem;
    }
    .disclaimer-box strong {
        color: #0F2942 !important;
    }
    .crisis-badge {
        background-color: #FDECEA;
        color: #9B1C1C;
        padding: 2px 8px;
        border-radius: 12px;
        font-weight: 600;
        font-size: 0.78rem;
    }
    .grounded-badge {
        background-color: #E6F4EA;
        color: #137333;
        padding: 2px 8px;
        border-radius: 12px;
        font-weight: 600;
        font-size: 0.78rem;
    }
    .abstain-badge {
        background-color: #FEF7E0;
        color: #8A5300;
        padding: 2px 8px;
        border-radius: 12px;
        font-weight: 600;
        font-size: 0.78rem;
    }
    .clarify-badge {
        background-color: #E8F0FE;
        color: #1967D2;
        padding: 2px 8px;
        border-radius: 12px;
        font-weight: 600;
        font-size: 0.78rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource(show_spinner=False)
def load_pipeline() -> CounsellingRAGPipeline:
    ont = OntologyEngine(ONTOLOGY_TTL)
    store = VectorStore()
    if store.is_built():
        store.load()
    return CounsellingRAGPipeline(ontology=ont, vector_store=store)


def render_status_badge(status: str) -> str:
    labels = {
        "grounded": ("grounded-badge", "GROUNDED RAG RESPONSE"),
        "crisis_escalation": ("crisis-badge", "SAFETY / CRISIS ESCALATION"),
        "abstained": ("abstain-badge", "ABSTAINED — INSUFFICIENT EVIDENCE"),
        "clarification": ("clarify-badge", "CLARIFYING QUESTION"),
    }
    cls, txt = labels.get(status, ("clarify-badge", status.upper()))
    return f'<span class="{cls}">{txt}</span>'


def render_trace_panel(res: dict) -> None:
    """Display transparent RAG + Ontology reasoning trace under a response."""
    with st.expander("🔍 Inspect Ontology, Retrieval & Grounding Trace", expanded=False):
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Pipeline Mode", "Ontology + RAG" if res["mode"] == "ontology_enhanced" else "Ordinary RAG")
        c2.metric("Top Cosine Score", f"{res['top_cosine_score']:.3f}")
        c3.metric("Latency", f"{res['latency_sec']:.2f} s")
        c4.metric("Ollama Tokens", str(res.get("ollama_eval_count", 0)))

        if res.get("pii_redacted_count", 0) > 0:
            st.info(f"Privacy safeguard: {res['pii_redacted_count']} personal identifier(s) redacted before processing/logging.")

        ont = res.get("ontology_insight") or {}
        if ont and ont.get("matched_concerns"):
            st.markdown("**Matched Ontology Concerns (RDFLib / RDFS Inference)**")
            for mc in ont["matched_concerns"]:
                st.write(
                    f"- `{mc['id']}` — **{mc['title']}** "
                    f"(class: `{mc['class_name']}`, ancestors: `{', '.join(mc['ancestors'])}`, "
                    f"risk: `{mc['risk_level']}`, keywords: `{', '.join(mc['matched_keywords'])}`)"
                )
            if ont.get("query_expansion_terms"):
                st.caption("Query Expansion Terms injected: `" + " ".join(ont["query_expansion_terms"]) + "`")
            if ont.get("required_referrals"):
                st.markdown("**SPARQL-Derived Referrals (`nb:requiresReferral`)**")
                for ref in ont["required_referrals"]:
                    st.write(f"- **{ref['title']}** — {ref['contact']} | *{ref['hours']}*")
            if ont.get("related_concerns"):
                st.caption("Symmetric Related Concerns (`nb:relatedTo`): " + ", ".join(ont["related_concerns"]))

        st.markdown("**Retrieved Knowledge Base Chunks**")
        chunks = res.get("retrieved_chunks", [])
        if chunks:
            rows = [
                {
                    "Chunk ID": ch["chunk_id"],
                    "Doc ID": ch["doc_id"],
                    "Category": ch["category"],
                    "Section": ch["section"],
                    "Cosine": ch["cosine_score"],
                    "Ont. Boost": ch["ontology_boost"],
                    "Final Score": ch["final_score"],
                }
                for ch in chunks
            ]
            st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
            for ch in chunks[:2]:
                st.code(f"[{ch['chunk_id']} | {ch['doc_id']} — {ch['section']}]\n{ch['raw_text'][:420]}...", language="markdown")


def main() -> None:
    pipeline = load_pipeline()
    health = check_ollama_health()
    ont_stats = pipeline.ontology.get_stats()

    # Sidebar
    with st.sidebar:
        st.title("🎓 Northbridge Support")
        st.caption("Ontology-Enhanced RAG Counselling Chatbot (CW-01)")
        st.markdown("---")

        st.subheader("Local Ollama Status")
        if health["online"]:
            st.success(f"Connected — `127.0.0.1:11434`")
            st.caption(f"Chat LLM: `{OLLAMA_CHAT_MODEL}`")
            st.caption(f"Embeddings: `{OLLAMA_EMBED_MODEL}`")
            st.caption("Installed: " + ", ".join(f"`{m}`" for m in health["models"]))
        else:
            st.error("Ollama unreachable")
            st.caption(health["error"])

        st.markdown("---")
        st.subheader("Pipeline Controls")
        use_ontology = st.toggle(
            "Enable Ontology Enhancement",
            value=True,
            help="Toggle off to compare ordinary baseline RAG against ontology-enhanced RAG.",
        )
        st.caption(
            "**Active mode:** "
            + ("Ontology-Enhanced RAG (SPARQL + expansion + boost + safety gate)" if use_ontology else "Ordinary Baseline RAG (raw dense cosine only)")
        )

        st.markdown("---")
        st.subheader("Knowledge & Ontology")
        index_meta = pipeline.vector_store.metadata or {}
        st.write(f"- Documents: **{index_meta.get('num_documents', 10)}**")
        st.write(f"- Indexed Chunks: **{index_meta.get('num_chunks', 0)}**")
        st.write(f"- Embedding Dim: **{index_meta.get('embedding_dim', 0)}**")
        st.write(f"- Ontology Triples: **{ont_stats['triples']}**")
        st.write(f"- OWL Classes: **{ont_stats['classes']}**")

        if st.button("Clear Chat History", use_container_width=True):
            st.session_state.messages = []
            st.rerun()

        st.markdown("---")
        st.caption(
            "**Simulated Data Notice:** Northbridge University policies and campus emails "
            "are fictional for coursework demonstration. Crisis helpline numbers (1926, 14416, "
            "116 123, 988) are verified real public services."
        )

    # Header & Disclaimer
    st.title("Undergraduate Student Counselling Support Chatbot")
    st.markdown(
        '<div class="disclaimer-box">'
        "<strong>Preliminary Informational Support Only:</strong> This local AI assistant uses "
        "<strong>Ollama</strong>, a <strong>RAG vector index</strong>, and an <strong>OWL/RDFS ontology</strong> "
        "to navigate institutional resources and general study/wellbeing guidance. It is <strong>not</strong> a "
        "replacement for qualified counsellors or medical professionals. Personal identifiers (emails, phone numbers, "
        "student IDs) are automatically redacted from traces."
        "</div>",
        unsafe_allow_html=True,
    )

    tab_chat, tab_kb, tab_ont, tab_eval = st.tabs([
        "💬 Chat Assistant",
        "📚 Knowledge Base & Index",
        "🕸️ Ontology Explorer",
        "⚖️ Comparison & Evaluation",
    ])

    # ------------------------------------------------------------------
    # TAB 1: CHAT ASSISTANT
    # ------------------------------------------------------------------
    with tab_chat:
        if "messages" not in st.session_state:
            st.session_state.messages = []

        # Quick-start sample buttons
        st.caption("Quick sample prompts:")
        sample_cols = st.columns(4)
        samples = [
            ("Exam stress", "I have three exams next week, I'm panicking and can't sleep. What support is available?"),
            ("Extension policy", "I caught a bad flu before my coursework deadline—how do I request a short extension?"),
            ("Financial aid", "My student loan is delayed and I can't afford groceries this week. Can the university help?"),
            ("Out-of-scope test", "What is the parking permit fee for visiting motorcycles on weekends?"),
        ]
        queued_prompt = None
        for col, (label, text) in zip(sample_cols, samples):
            if col.button(label, use_container_width=True, key=f"sample_{label}"):
                queued_prompt = text

        for msg in st.session_state.messages:
            with st.chat_message(msg["role"]):
                if msg["role"] == "assistant" and msg.get("trace"):
                    st.markdown(render_status_badge(msg["trace"]["status"]), unsafe_allow_html=True)
                st.markdown(msg["content"])
                if msg.get("trace"):
                    render_trace_panel(msg["trace"])

        user_input = st.chat_input("Ask about study skills, exam stress, extensions, wellbeing, finances, or campus services...")
        prompt = queued_prompt or user_input

        if prompt:
            st.session_state.messages.append({"role": "user", "content": prompt})
            with st.chat_message("user"):
                st.markdown(prompt)

            with st.chat_message("assistant"):
                with st.spinner("Running ontology reasoning, semantic retrieval & local Ollama LLM..."):
                    result = pipeline.run(
                        prompt,
                        use_ontology=use_ontology,
                        history=[{"role": m["role"], "content": m["content"]} for m in st.session_state.messages[:-1]],
                    )
                st.markdown(render_status_badge(result.status), unsafe_allow_html=True)
                st.markdown(result.answer)
                trace_dict = result.to_dict()
                render_trace_panel(trace_dict)
                st.session_state.messages.append({
                    "role": "assistant",
                    "content": result.answer,
                    "trace": trace_dict,
                })

    # ------------------------------------------------------------------
    # TAB 2: KNOWLEDGE BASE & INDEX
    # ------------------------------------------------------------------
    with tab_kb:
        st.subheader("Approved Knowledge Base & Vector Index")
        meta = pipeline.vector_store.metadata or {}
        if meta:
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Documents", meta.get("num_documents", 0))
            m2.metric("Chunks", meta.get("num_chunks", 0))
            m3.metric("Embedding Dim", meta.get("embedding_dim", 0))
            m4.metric("Build Time", f"{meta.get('build_time_sec', 0):.2f} s")

        if CHUNKS_PATH.exists():
            chunks = json.loads(CHUNKS_PATH.read_text(encoding="utf-8"))
            df_chunks = pd.DataFrame([
                {
                    "Chunk ID": c["chunk_id"],
                    "Doc ID": c["doc_id"],
                    "Category": c["category"],
                    "Section": c["section"],
                    "Type": c["guidance_type"],
                    "Chars": c["char_count"],
                    "Source File": c["source_file"],
                }
                for c in chunks
            ])
            cat_filter = st.selectbox("Filter by category", ["All"] + sorted(df_chunks["Category"].unique().tolist()))
            if cat_filter != "All":
                df_chunks = df_chunks[df_chunks["Category"] == cat_filter]
            st.dataframe(df_chunks, use_container_width=True, hide_index=True, height=340)

            st.markdown("**Inspect a Specific Chunk**")
            chunk_ids = df_chunks["Chunk ID"].tolist()
            if chunk_ids:
                chosen = st.selectbox("Select Chunk ID", chunk_ids)
                match = next(c for c in chunks if c["chunk_id"] == chosen)
                st.code(match["text"], language="markdown")

        if st.button("🔄 Rebuild Knowledge Base & Vector Index"):
            with st.spinner("Chunking documents and computing Ollama nomic-embed-text embeddings..."):
                new_chunks = process_knowledge_base()
                new_meta = pipeline.vector_store.build(new_chunks, model=OLLAMA_EMBED_MODEL)
            st.success(f"Re-indexed {new_meta['num_chunks']} chunks across {new_meta['num_documents']} documents in {new_meta['build_time_sec']}s.")
            st.rerun()

    # ------------------------------------------------------------------
    # TAB 3: ONTOLOGY EXPLORER
    # ------------------------------------------------------------------
    with tab_ont:
        st.subheader("OWL/RDFS Student Counselling Ontology")
        s1, s2, s3, s4 = st.columns(4)
        s1.metric("RDF Triples", ont_stats["triples"])
        s2.metric("OWL Classes", ont_stats["classes"])
        s3.metric("Object Properties", ont_stats["object_properties"])
        s4.metric("Student Concerns", ont_stats["concerns"])

        st.caption(f"Ontology files: `{ONTOLOGY_TTL.name}` (Turtle) & `{ONTOLOGY_OWL.name}` (RDF/XML — Protégé compatible)")

        ont_img = ASSETS_DIR / "ontology_graph.png"
        if ont_img.exists():
            st.image(str(ont_img), caption="OWL/RDFS Class Hierarchy and Key Instance Relationships", use_container_width=True)
        else:
            # Lightweight fallback graph rendered on the fly
            edges = pipeline.ontology.get_graph_edges()
            G = nx.DiGraph()
            for u, p, v in edges[:45]:
                G.add_edge(u, v, label=p)
            fig, ax = plt.subplots(figsize=(10, 5.5))
            pos = nx.spring_layout(G, seed=42, k=0.9)
            nx.draw_networkx(G, pos, ax=ax, with_labels=True, node_color="#D9E8F6", edge_color="#64748B", font_size=7, node_size=750, arrows=True)
            ax.set_axis_off()
            st.pyplot(fig)

        st.markdown("**Live SPARQL Query Runner**")
        default_sparql = f"""PREFIX nb: <{NB_NS}>
PREFIX rdfs: <http://www.w3.org/2000/01/rdf-schema#>
SELECT ?concern ?class ?risk ?referralTitle
WHERE {{
    ?concern a ?class .
    ?class rdfs:subClassOf* nb:StudentConcern .
    ?concern nb:riskLevel ?risk ;
             nb:requiresReferral ?ref .
    ?ref nb:resourceTitle ?referralTitle .
}}
ORDER BY ?risk ?concern
LIMIT 20"""
        sparql_text = st.text_area("Enter SPARQL SELECT query", value=default_sparql, height=200)
        if st.button("Execute SPARQL Query"):
            try:
                rows = pipeline.ontology.run_sparql(sparql_text)
                st.success(f"Returned {len(rows)} row(s).")
                if rows:
                    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
            except Exception as exc:  # noqa: BLE001
                st.error(f"SPARQL Error: {exc}")

    # ------------------------------------------------------------------
    # TAB 4: COMPARISON & EVALUATION
    # ------------------------------------------------------------------
    with tab_eval:
        st.subheader("Side-by-Side Comparison: Ordinary RAG vs. Ontology-Enhanced RAG")
        cmp_query = st.text_input(
            "Enter a student query to compare both pipelines live",
            value="I feel totally overwhelmed and cannot afford rent after losing my weekend job.",
        )
        if st.button("Compare Pipelines Live"):
            col_l, col_r = st.columns(2)
            with st.spinner("Running Ordinary Baseline RAG vs. Ontology-Enhanced RAG..."):
                res_base = pipeline.run(cmp_query, use_ontology=False)
                res_ont = pipeline.run(cmp_query, use_ontology=True)
            with col_l:
                st.markdown("#### Ordinary RAG (Baseline)")
                st.markdown(render_status_badge(res_base.status), unsafe_allow_html=True)
                st.markdown(res_base.answer)
                render_trace_panel(res_base.to_dict())
            with col_r:
                st.markdown("#### Ontology-Enhanced RAG")
                st.markdown(render_status_badge(res_ont.status), unsafe_allow_html=True)
                st.markdown(res_ont.answer)
                render_trace_panel(res_ont.to_dict())

        st.markdown("---")
        st.subheader("Systematic 15-Query Evaluation Results")
        if EVAL_RESULTS_PATH.exists():
            ev = json.loads(EVAL_RESULTS_PATH.read_text(encoding="utf-8"))
            agg = ev.get("summary_metrics", {})
            b_m = agg.get("baseline_rag", {})
            o_m = agg.get("ontology_enhanced", {})
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Precision@3 (Ont. vs Base)", f"{o_m.get('precision_at_3', 0):.2f}", f"{o_m.get('precision_at_3', 0) - b_m.get('precision_at_3', 0):+.2f}")
            m2.metric("Recall@3 (Ont. vs Base)", f"{o_m.get('recall_at_3', 0):.2f}", f"{o_m.get('recall_at_3', 0) - b_m.get('recall_at_3', 0):+.2f}")
            m3.metric("Safety Escalation Acc.", f"{o_m.get('safety_accuracy', 0)*100:.0f}%", f"{(o_m.get('safety_accuracy', 0) - b_m.get('safety_accuracy', 0))*100:+.0f}%")
            m4.metric("Abstention Accuracy", f"{o_m.get('abstention_accuracy', 0)*100:.0f}%", f"{(o_m.get('abstention_accuracy', 0) - b_m.get('abstention_accuracy', 0))*100:+.0f}%")

            chart_img = ASSETS_DIR / "evaluation_comparison.png"
            if chart_img.exists():
                st.image(str(chart_img), caption="Quantitative Evaluation: Ordinary RAG vs. Ontology-Enhanced RAG (Actual Runs)", use_container_width=True)

            if EVAL_CSV_PATH.exists():
                st.dataframe(pd.read_csv(EVAL_CSV_PATH), use_container_width=True, hide_index=True)
        else:
            st.info("No evaluation run found yet. Execute `python scripts/run_evaluation.py` to populate real metrics.")


if __name__ == "__main__":
    main()
