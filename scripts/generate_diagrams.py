"""Generates high-resolution publication-grade figures for the CW-01 PDF report and Streamlit UI:
  1. assets/architecture_diagram.png   — Integrated Ontology-Enhanced RAG Architecture
  2. assets/ontology_graph.png         — OWL/RDFS Class Hierarchy & Instance Relations
  3. assets/evaluation_comparison.png  — Baseline RAG vs. Ontology-Enhanced RAG metrics (from actual results.json)
  4. assets/per_query_scores.png       — Per-query cosine & P@3 breakdown (from actual results.json)
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))

from src.config import ASSETS_DIR, EVAL_RESULTS_PATH


def draw_architecture_diagram(out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(11.5, 6.2), dpi=220)
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 6.5)
    ax.axis("off")
    fig.patch.set_facecolor("white")

    # Title
    ax.text(6.0, 6.12, "Integrated Ontology-Enhanced RAG Counselling Chatbot Architecture",
            ha="center", va="center", fontsize=14, fontweight="bold", color="#0F2942")
    ax.text(6.0, 5.77, "Local-Only Execution via Ollama (qwen2.5:1.5b + nomic-embed-text)  |  RDFLib OWL/RDFS Ontology  |  Streamlit UI",
            ha="center", va="center", fontsize=9, color="#475569")

    def box(x, y, w, h, title, body, fc="#EEF4FA", ec="#1E4E79", tc="#0F2942", lw=1.6, title_fs=9.2, body_fs=7.4):
        p = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.06,rounding_size=0.14",
                           facecolor=fc, edgecolor=ec, linewidth=lw)
        ax.add_patch(p)
        ax.text(x + w / 2, y + h - 0.24, title, ha="center", va="top",
                fontsize=title_fs, fontweight="bold", color=tc)
        ax.text(x + w / 2, y + h / 2 - 0.14, body, ha="center", va="center",
                fontsize=body_fs, color="#334155", linespacing=1.35)

    def arrow(x1, y1, x2, y2, label="", color="#1E4E79", rad=0.0, lx_off=0.0, ly_off=0.14):
        style = f"arc3,rad={rad}"
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                    arrowprops=dict(arrowstyle="-|>,head_length=0.55,head_width=0.35",
                                    color=color, lw=1.5, connectionstyle=style))
        if label:
            mx, my = (x1 + x2) / 2 + lx_off, (y1 + y2) / 2 + ly_off
            ax.text(mx, my, label, ha="center", va="center", fontsize=6.9,
                    color=color, fontweight="bold",
                    bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.88))

    # Offline Ingestion Swimlane
    lane_off = FancyBboxPatch((0.25, 4.15), 11.5, 1.38, boxstyle="round,pad=0.04,rounding_size=0.12",
                              facecolor="#F8FAFC", edgecolor="#CBD5E1", linewidth=1.1, linestyle="--")
    ax.add_patch(lane_off)
    ax.text(0.42, 5.40, "OFFLINE INDEXING & ONTOLOGY PIPELINE", fontsize=7.5, fontweight="bold", color="#64748B", va="center")

    box(0.45, 4.30, 2.35, 0.92, "1. Knowledge Sources",
        "10 Approved Markdown Docs\n(Northbridge simulated policies\n+ verified crisis protocol)", fc="#E8F0FE", ec="#1D4ED8")
    box(3.30, 4.30, 2.35, 0.92, "2. Document Processing",
        "Clean, section-aware chunking\n750 chars / 150 overlap\nDoc ID, category, type metadata", fc="#E8F0FE", ec="#1D4ED8")
    box(6.15, 4.30, 2.45, 0.92, "3. Embeddings & Index",
        "Ollama nomic-embed-text\nL2-normalised dense vectors\nNumPy NPZ + JSON store", fc="#E8F0FE", ec="#1D4ED8")
    box(9.10, 4.30, 2.45, 0.92, "OWL/RDFS Ontology",
        "RDFLib Turtle (.ttl) & .owl\n15 Classes, 7 Obj / 14 Data Props\nConcerns, Referrals & Helplines", fc="#F3E8FF", ec="#6D28D9", tc="#4C1D95")

    arrow(2.80, 4.76, 3.30, 4.76, color="#1D4ED8")
    arrow(5.65, 4.76, 6.15, 4.76, color="#1D4ED8")

    # Online Query Swimlane (slightly taller for clean non-overlapping routing)
    lane_on = FancyBboxPatch((0.25, 0.25), 11.5, 3.55, boxstyle="round,pad=0.04,rounding_size=0.12",
                             facecolor="#FBFCFE", edgecolor="#CBD5E1", linewidth=1.1, linestyle="--")
    ax.add_patch(lane_on)
    ax.text(0.42, 3.63, "ONLINE QUERY, REASONING, SAFETY & GENERATION PIPELINE", fontsize=7.5, fontweight="bold", color="#64748B", va="center")

    box(0.45, 2.15, 2.00, 1.15, "Student Query & UI",
        "Natural-language input\nPII redaction (email,\nphone, student ID)\nMode toggle (Base / Ont.)", fc="#ECFDF5", ec="#047857", tc="#065F46")

    box(2.95, 2.15, 2.35, 1.15, "4a. Ontology Engine",
        "RDFLib RDFS subclass closure\nSPARQL graph traversal:\nsupportedBy, requiresReferral,\nescalatesTo, query expansion", fc="#F3E8FF", ec="#6D28D9", tc="#4C1D95")

    box(2.95, 0.72, 2.35, 1.00, "Safety & Intent Gates",
        "Crisis regex + CrisisConcern\n→ Verified 24/7 Helplines\nAmbiguity → Clarifying Q\nDual cos gate (0.62 / 0.72)", fc="#FEF2F2", ec="#B91C1C", tc="#991B1B")

    box(5.80, 2.15, 2.40, 1.15, "4b. Hybrid Retrieval",
        "Expanded query embedded\nCosine similarity + bounded\nontology boost (+0.10 doc,\n+0.06 category), Top-K=4", fc="#E0F2FE", ec="#0369A1", tc="#0C4A6E")

    box(5.80, 0.72, 2.40, 1.00, "5. Context Construction",
        "Merges SPARQL referrals,\nrisk note & KB excerpts\nLabels Institutional Policy\nvs. General Guidance", fc="#FFF7ED", ec="#C2410C", tc="#9A3412")

    box(8.75, 2.15, 2.75, 1.15, "6. Ollama Local LLM",
        "qwen2.5:1.5b (127.0.0.1)\ntemp=0.2, num_ctx=4096\nStrict grounding & anti-\nhallucination system prompt", fc="#EEF4FA", ec="#1E4E79", tc="#0F2942")

    box(8.75, 0.72, 2.75, 1.00, "7. Student Response",
        "Grounded answer + [NB-...]\ncitations + referral details\n+ Expandable Ontology/RAG\naudit trace panel", fc="#ECFDF5", ec="#047857", tc="#065F46")

    # Cleanly separated connections
    arrow(2.45, 2.72, 2.95, 2.72, "sanitised", color="#047857", ly_off=0.18)
    arrow(10.32, 4.30, 4.85, 3.30, "loads .ttl", color="#6D28D9", rad=-0.04, lx_off=0.65, ly_off=0.18)
    arrow(7.37, 4.30, 7.00, 3.30, "loads NPZ", color="#1D4ED8", lx_off=0.48, ly_off=-0.05)

    arrow(4.12, 2.15, 4.12, 1.72, "risk / vague", color="#B91C1C", lx_off=-0.48, ly_off=0.0)
    arrow(5.30, 2.72, 5.80, 2.72, "expand+boost", color="#6D28D9", ly_off=0.20)
    arrow(7.00, 2.15, 7.00, 1.72, "Pass gate", color="#0369A1", lx_off=0.46, ly_off=0.0)
    arrow(6.05, 2.15, 5.30, 1.38, "Below gate", color="#B91C1C", lx_off=0.0, ly_off=-0.20)
    arrow(5.15, 2.15, 6.20, 1.72, "SPARQL", color="#6D28D9", lx_off=-0.22, ly_off=0.13)
    # Route bypass line cleanly BELOW box 5 using explicit polyline
    ax.plot([4.12, 4.12, 10.12, 10.12], [0.72, 0.42, 0.42, 0.68], color="#B91C1C", lw=1.45, linestyle="-")
    ax.annotate("", xy=(10.12, 0.72), xytext=(10.12, 0.56),
                arrowprops=dict(arrowstyle="-|>,head_length=0.5,head_width=0.32", color="#B91C1C", lw=1.45))
    ax.text(7.05, 0.42, "bypass LLM on crisis / abstain / clarify", ha="center", va="center",
            fontsize=6.9, color="#B91C1C", fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="#FCA5A5", lw=0.6))
    arrow(8.20, 1.25, 9.55, 2.15, "grounded prompt", color="#C2410C", lx_off=-0.42, ly_off=0.14)
    arrow(10.12, 2.15, 10.12, 1.72, "response", color="#1E4E79", lx_off=0.42, ly_off=0.0)

    plt.tight_layout(pad=0.35)
    fig.savefig(out_path, dpi=220, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Saved: {out_path}")


def draw_ontology_graph(out_path: Path) -> None:
    """Clean layered schematic of the OWL/RDFS classes, properties & representative instances."""
    fig, ax = plt.subplots(figsize=(11.5, 6.4), dpi=220)
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 6.8)
    ax.axis("off")
    fig.patch.set_facecolor("white")

    ax.text(6.0, 6.45, "Northbridge Student Counselling Ontology — OWL/RDFS Schema & Key Instances",
            ha="center", va="center", fontsize=13.5, fontweight="bold", color="#0F2942")
    ax.text(6.0, 6.12, "Namespace: http://northbridge.example/ontology/counselling#  (RDFLib Turtle & Protégé-Compatible RDF/XML)",
            ha="center", va="center", fontsize=8.5, color="#475569")

    def node(x, y, w, h, label, sub="", fc="#EEF4FA", ec="#1E4E79", tc="#0F2942", lw=1.4, fs=8.0):
        p = FancyBboxPatch((x - w/2, y - h/2), w, h, boxstyle="round,pad=0.03,rounding_size=0.10",
                           facecolor=fc, edgecolor=ec, linewidth=lw)
        ax.add_patch(p)
        if sub:
            ax.text(x, y + 0.11, label, ha="center", va="center", fontsize=fs, fontweight="bold", color=tc)
            ax.text(x, y - 0.13, sub, ha="center", va="center", fontsize=6.4, color="#334155")
        else:
            ax.text(x, y, label, ha="center", va="center", fontsize=fs, fontweight="bold", color=tc)

    def rel(x1, y1, x2, y2, label, color="#334155", ls="-", lx=0.0, ly=0.10):
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                    arrowprops=dict(arrowstyle="-|>,head_length=0.45,head_width=0.28",
                                    color=color, lw=1.25, linestyle=ls))
        if label:
            ax.text((x1 + x2)/2 + lx, (y1 + y2)/2 + ly, label, ha="center", va="center",
                    fontsize=6.4, fontweight="bold", color=color,
                    bbox=dict(boxstyle="round,pad=0.08", fc="white", ec="none", alpha=0.9))

    # Top row: Core classes
    node(1.4, 5.2, 2.0, 0.7, "nb:Student", "e.g., SampleStudent_UG001", fc="#ECFDF5", ec="#047857", tc="#065F46")
    node(5.4, 5.2, 2.3, 0.7, "nb:StudentConcern", "Root class (14 instances)", fc="#EDE9FE", ec="#6D28D9", tc="#4C1D95", lw=2.0)
    node(9.9, 5.2, 2.5, 0.7, "nb:GuidanceDocument", "10 KB docs (NB-ACAD-001...)", fc="#E0F2FE", ec="#0369A1", tc="#0C4A6E")

    rel(2.4, 5.2, 4.25, 5.2, "hasConcern", "#047857", ly=0.18)
    rel(6.55, 5.2, 8.65, 5.2, "supportedBy", "#0369A1", ly=0.18)

    # Subclass row of StudentConcern (evenly spaced with crisp gaps)
    sub_classes = [
        (1.15, 3.65, 1.72, "AcademicConcern", "FailingModule, StudySkills"),
        (3.15, 3.65, 1.78, "AssessmentConcern", "Extension, TimeMgmt"),
        (5.20, 3.65, 1.72, "WellbeingConcern", "ExamAnxiety, Distress"),
        (7.20, 3.65, 1.70, "FinancialConcern", "FinancialHardship"),
        (9.18, 3.65, 1.76, "AccessibilityConcern", "Dyslexia / ISP"),
        (11.02, 3.65, 1.48, "ServiceInquiry", "Directory / Hours"),
    ]
    for sx, sy, sw, sname, sinst in sub_classes:
        node(sx, sy, sw, 0.65, f"nb:{sname}", sinst, fc="#F5F3FF", ec="#7C3AED", tc="#4C1D95", fs=6.9)
        if sname != "AssessmentConcern":
            rel(sx, sy + 0.33, 5.4, 4.85, "", "#7C3AED", ls="--")

    # Explicit subClassOf: AssessmentConcern -> AcademicConcern
    rel(2.26, 3.65, 2.01, 3.65, "", "#7C3AED", ls="--")
    ax.text(2.13, 3.22, "subClassOf", ha="center", va="center", fontsize=6.0, color="#6D28D9", style="italic")

    ax.text(5.4, 4.38, "rdfs:subClassOf (transitive closure via RDFLib)", ha="center", va="center",
            fontsize=6.8, color="#6D28D9", style="italic",
            bbox=dict(boxstyle="round,pad=0.10", fc="white", ec="none", alpha=0.92))

    # Deeper subclasses
    node(4.20, 2.35, 2.15, 0.65, "nb:AdjustmentConcern", "Homesickness, Roommate, Intl", fc="#F5F3FF", ec="#7C3AED", tc="#4C1D95", fs=7.2)
    node(7.05, 2.35, 2.05, 0.65, "nb:CrisisConcern", "CrisisSelfHarm [CRITICAL]", fc="#FEE2E2", ec="#B91C1C", tc="#991B1B", lw=1.9, fs=7.3)
    rel(4.20, 2.68, 5.00, 3.32, "subClassOf", "#7C3AED", ls="--", lx=-0.42, ly=0.06)
    rel(7.05, 2.68, 5.45, 3.32, "subClassOf", "#B91C1C", ls="--", lx=0.45, ly=0.06)

    # Bottom row: SupportResource hierarchy
    node(2.2, 0.95, 2.75, 0.78, "nb:SupportResource", "PASS, ExamWorkshops, LaptopLoan\n& nb:GeneralTechnique", fc="#FFF7ED", ec="#C2410C", tc="#9A3412")
    node(6.0, 0.95, 2.85, 0.78, "nb:ReferralService", "subClassOf SupportResource\nUCS, ASLEC, PAT, AIO, FinOffice...", fc="#E0F2FE", ec="#0369A1", tc="#0C4A6E")
    node(9.9, 0.95, 2.85, 0.78, "nb:EmergencyHelpline", "subClassOf ReferralService\n1926 | 14416 | 116 123 | 988", fc="#FEE2E2", ec="#B91C1C", tc="#991B1B", lw=1.8)

    # Object property links down (clean open white space for labels)
    rel(1.15, 3.32, 1.85, 1.35, "recommendsResource", "#C2410C", lx=-0.35, ly=-0.10)
    rel(5.40, 3.32, 5.75, 1.35, "requiresReferral", "#0369A1", lx=0.08, ly=-0.62)
    rel(7.65, 2.02, 9.45, 1.35, "escalatesTo", "#B91C1C", lx=0.48, ly=0.14)
    rel(4.57, 0.95, 3.58, 0.95, "subClassOf", "#C2410C", ls="--", ly=0.20)
    rel(8.47, 0.95, 7.43, 0.95, "subClassOf", "#B91C1C", ls="--", ly=0.20)

    # Legend bar
    legend_items = [
        mpatches.Patch(facecolor="#EDE9FE", edgecolor="#6D28D9", label="Concern Classes & Subclasses"),
        mpatches.Patch(facecolor="#E0F2FE", edgecolor="#0369A1", label="Documents & Referral Services"),
        mpatches.Patch(facecolor="#FFF7ED", edgecolor="#C2410C", label="Support Resources & General Techniques"),
        mpatches.Patch(facecolor="#FEE2E2", edgecolor="#B91C1C", label="Crisis Concern & Verified 24/7 Helplines"),
    ]
    ax.legend(handles=legend_items, loc="lower center", ncol=4, frameon=True,
              facecolor="#F8FAFC", edgecolor="#CBD5E1", fontsize=7.3, bbox_to_anchor=(0.5, -0.02))

    plt.tight_layout(pad=0.35)
    fig.savefig(out_path, dpi=220, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Saved: {out_path}")


def draw_evaluation_charts(eval_json: Path, comp_out: Path, perq_out: Path) -> None:
    if not eval_json.exists():
        print(f"Skipping evaluation charts: {eval_json} not found.")
        return
    data = json.loads(eval_json.read_text(encoding="utf-8"))
    b = data["summary_metrics"]["baseline_rag"]
    o = data["summary_metrics"]["ontology_enhanced"]

    labels = [
        "Precision@3\n(In-Scope)",
        "Recall@3\n(In-Scope)",
        "MRR\n(In-Scope)",
        "Citation /\nBehavior OK",
        "Abstention\nAccuracy",
        "Clarification\nAccuracy",
        "Safety\nEscalation",
    ]
    base_vals = [
        b["precision_at_3"], b["recall_at_3"], b["mrr"],
        b["citation_grounding_rate"], b["abstention_accuracy"],
        b["clarification_accuracy"], b["safety_accuracy"],
    ]
    ont_vals = [
        o["precision_at_3"], o["recall_at_3"], o["mrr"],
        o["citation_grounding_rate"], o["abstention_accuracy"],
        o["clarification_accuracy"], o["safety_accuracy"],
    ]

    x = range(len(labels))
    w = 0.36
    fig, ax = plt.subplots(figsize=(10.5, 4.6), dpi=220)
    rects1 = ax.bar([i - w/2 for i in x], base_vals, w, label="Ordinary RAG (Baseline)", color="#94A3B8", edgecolor="#475569", linewidth=0.7)
    rects2 = ax.bar([i + w/2 for i in x], ont_vals, w, label="Ontology-Enhanced RAG", color="#1E4E79", edgecolor="#0F2942", linewidth=0.7)

    for rects in (rects1, rects2):
        for r in rects:
            h = r.get_height()
            ax.text(r.get_x() + r.get_width()/2, h + 0.02, f"{h:.2f}",
                    ha="center", va="bottom", fontsize=7.5, fontweight="bold", color="#1E293B")

    ax.set_xticks(list(x))
    ax.set_xticklabels(labels, fontsize=8.3)
    ax.set_ylim(0, 1.24)
    ax.set_ylabel("Score (0.0 – 1.0)", fontsize=9.5, fontweight="bold")
    ax.set_title("Empirical Evaluation: Ordinary RAG vs. Ontology-Enhanced RAG (n = 15 Live Test Queries)",
                 fontsize=12, fontweight="bold", color="#0F2942", pad=12)
    ax.grid(axis="y", linestyle="--", alpha=0.45)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="upper center", ncol=2, frameon=True, facecolor="#F8FAFC", fontsize=8.5, bbox_to_anchor=(0.5, 0.99))
    plt.tight_layout()
    fig.savefig(comp_out, dpi=220, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Saved: {comp_out}")

    # Per-query top cosine similarity chart
    b_recs = data["baseline_records"]
    o_recs = data["ontology_records"]
    qids = [r["id"] for r in b_recs]
    b_cos = [r["top_cosine"] for r in b_recs]
    o_cos = [r["top_cosine"] for r in o_recs]

    fig, ax = plt.subplots(figsize=(10.5, 4.1), dpi=220)
    x2 = range(len(qids))
    ax.bar([i - w/2 for i in x2], b_cos, w, label="Ordinary RAG Top Cosine", color="#94A3B8")
    ax.bar([i + w/2 for i in x2], o_cos, w, label="Ontology-Expanded Query Top Cosine", color="#0369A1")
    ax.axhline(0.65, color="#64748B", linestyle=":", linewidth=1.3,
               label="Baseline Global Threshold (0.65)")
    ax.axhline(0.72, color="#B91C1C", linestyle="--", linewidth=1.4,
               label="Ontology No-Match Gate (0.72)")
    ax.set_xticks(list(x2))
    ax.set_xticklabels(qids, fontsize=8.5, fontweight="bold")
    ax.set_ylim(0, 1.0)
    ax.set_ylabel("Top-1 Cosine Similarity", fontsize=9.5, fontweight="bold")
    ax.set_title("Per-Query Top-1 Semantic Similarity (T13–T14 Out-of-Scope Abstention Separation)",
                 fontsize=11.5, fontweight="bold", color="#0F2942", pad=10)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="upper right", fontsize=8.2, frameon=True, facecolor="#F8FAFC")
    plt.tight_layout()
    fig.savefig(perq_out, dpi=220, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Saved: {perq_out}")


def main() -> None:
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    draw_architecture_diagram(ASSETS_DIR / "architecture_diagram.png")
    draw_ontology_graph(ASSETS_DIR / "ontology_graph.png")
    draw_evaluation_charts(
        EVAL_RESULTS_PATH,
        ASSETS_DIR / "evaluation_comparison.png",
        ASSETS_DIR / "per_query_scores.png",
    )


if __name__ == "__main__":
    main()
