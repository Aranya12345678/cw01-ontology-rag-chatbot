# Ontology-Enhanced RAG Counselling Support Chatbot (CW-01)

A locally hosted, privacy-preserving undergraduate counselling support chatbot combining:
- **Local LLM & Embeddings:** [Ollama](https://ollama.com/) (`qwen2.5:1.5b` for grounded response generation + `nomic-embed-text` for dense semantic retrieval)
- **RAG Pipeline:** Section-aware document chunking, persistent NumPy cosine-similarity vector store, metadata boosting, and evidence-sufficiency abstention gating
- **OWL/RDFS Ontology:** Structured domain knowledge graph built with **RDFLib** (`ontology/counselling_ontology.ttl` and Protégé-compatible `.owl`), featuring subclass reasoning, SPARQL traversal, query expansion, ambiguity detection, and deterministic crisis escalation
- **Interface:** Multi-tab **Streamlit** web application with transparent Ontology & RAG inspection traces and a live side-by-side comparison mode (Ordinary RAG vs. Ontology-Enhanced RAG)

> **Important Disclaimer:** All Northbridge University policies, room numbers, emails, and funding figures in `knowledge_base/` are **simulated fictional data** created solely for academic coursework demonstration. Public crisis helpline numbers (`1926`, `14416`, `116 123`, `988`) are verified real-world 24/7 services. This system provides informational and preliminary navigation support only—it does **not** diagnose, treat, or replace qualified human counsellors.

---

## Repository Structure

```text
cw01_chatbot/
├── app.py                         # Multi-tab Streamlit UI
├── requirements.txt               # Python dependencies
├── knowledge_base/                # 10 approved Markdown guidance documents
├── ontology/
│   ├── counselling_ontology.ttl   # OWL/RDFS ontology (Turtle)
│   └── counselling_ontology.owl   # OWL/RDFS ontology (RDF/XML, Protégé-compatible)
├── src/
│   ├── config.py                  # Central paths, models & thresholds
│   ├── document_processor.py      # Text cleaning, section-aware chunking & metadata
│   ├── vector_store.py            # Ollama embeddings + cosine index + boosting
│   ├── ontology_engine.py         # RDFLib RDFS inference + SPARQL reasoning
│   └── rag_pipeline.py            # Integrated orchestrator + safety & PII guards
├── scripts/
│   ├── build_ontology.py          # Generates .ttl and .owl ontology files
│   ├── ingest.py                  # Processes KB and builds vector index
│   ├── run_evaluation.py          # Live 15-query benchmark (Base vs Ontology RAG)
│   ├── generate_diagrams.py       # Generates architecture, ontology & eval charts
│   └── generate_report_pdf.py     # Builds the final <=25-page technical PDF report
├── evaluation/
│   ├── test_queries.json          # 15 representative test queries (incl. safety/abstention)
│   ├── results.json               # Real measured outputs (generated)
│   └── summary.csv                # Side-by-side metric table (generated)
└── assets/                        # Diagrams & genuine screenshots (E1–E8)
```

---

## Setup & Reproducibility Instructions

### 1. Prerequisites
- Python **3.11+** (tested on Python 3.13.14 on Windows)
- [Ollama](https://ollama.com/) installed and running locally at `http://127.0.0.1:11434`

### 2. Pull Local Models via Ollama
```bash
ollama pull qwen2.5:1.5b
ollama pull nomic-embed-text
ollama list
```

### 3. Install Python Dependencies
```bash
pip install -r requirements.txt
```

### 4. Build Ontology & Ingest Knowledge Base
```bash
python scripts/build_ontology.py
python scripts/ingest.py
```

### 5. Run the Streamlit Chatbot Interface
```bash
streamlit run app.py
```
Open the local URL printed by Streamlit (typically `http://localhost:8501`).

### 6. Reproduce Evaluation Results
```bash
python scripts/run_evaluation.py
python scripts/generate_diagrams.py
```

---

## Safety, Privacy & Ethics Features
- **Local-only inference:** Zero student queries leave the machine (Ollama runs on `127.0.0.1:11434`).
- **Automatic PII redaction:** Emails, phone numbers, and student IDs are masked before trace display/logging.
- **Deterministic crisis escalation:** High-risk disclosures bypass speculative LLM phrasing to immediately surface verified 24/7 helplines (`1926`, `14416`, `116 123`, `988`) plus simulated campus urgent support.
- **Dual-threshold abstention gate:** Queries matching an ontology concern use a calibrated cosine floor of `0.62`, while unmatched out-of-scope queries require `0.72` (`0.65` global baseline). Below threshold, the system abstains rather than fabricating institutional policies.
- **Institutional vs. general separation:** Prompts and KB metadata explicitly distinguish approved university documents (`[NB-...]`) from general evidence-based techniques.
