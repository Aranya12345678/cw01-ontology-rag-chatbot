"""Quick diagnostic checking ontology matching and cosine similarity separation across test queries."""
import json
import sys
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))

from src.config import TEST_QUERIES_PATH
from src.ontology_engine import OntologyEngine
from src.vector_store import VectorStore

qs = json.loads(TEST_QUERIES_PATH.read_text(encoding="utf-8"))
oe = OntologyEngine()
vs = VectorStore()
vs.load()

for q in qs:
    ins = oe.analyze_query(q["query"])
    b_hits, _ = vs.search(q["query"], top_k=3)
    o_hits, _ = vs.search(
        q["query"],
        top_k=3,
        expansion_terms=ins.query_expansion_terms,
        boost_source_files=ins.target_source_files,
        boost_categories=ins.target_categories,
    )
    matched = [m["id"] for m in ins.matched_concerns[:2]]
    print(
        f"{q['id']} ({q['type']:13s}) | ambig={str(ins.is_ambiguous):5s} | crisis={str(ins.is_crisis):5s} "
        f"| base={b_hits[0]['cosine_score']:.3f} {[h['doc_id'] for h in b_hits]} "
        f"| ont={o_hits[0]['cosine_score']:.3f} {[h['doc_id'] for h in o_hits]} "
        f"| matched={matched}"
    )
