"""Central configuration for the Ontology-Enhanced RAG Counselling Chatbot."""
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
KB_DIR = BASE_DIR / "knowledge_base"
ONTOLOGY_DIR = BASE_DIR / "ontology"
ONTOLOGY_TTL = ONTOLOGY_DIR / "counselling_ontology.ttl"
ONTOLOGY_OWL = ONTOLOGY_DIR / "counselling_ontology.owl"
DATA_DIR = BASE_DIR / "data"
CHUNKS_PATH = DATA_DIR / "chunks.json"
INDEX_PATH = DATA_DIR / "vector_index.npz"
META_PATH = DATA_DIR / "index_metadata.json"
EVAL_DIR = BASE_DIR / "evaluation"
TEST_QUERIES_PATH = EVAL_DIR / "test_queries.json"
EVAL_RESULTS_PATH = EVAL_DIR / "results.json"
EVAL_CSV_PATH = EVAL_DIR / "summary.csv"
ASSETS_DIR = BASE_DIR / "assets"

# Ollama local server configuration
OLLAMA_BASE_URL = "http://127.0.0.1:11434"
OLLAMA_CHAT_MODEL = "qwen2.5:1.5b"
OLLAMA_EMBED_MODEL = "nomic-embed-text"
OLLAMA_TIMEOUT_SEC = 120
OLLAMA_TEMPERATURE = 0.2
OLLAMA_NUM_CTX = 4096
OLLAMA_NUM_PREDICT = 512

# Document chunking configuration
CHUNK_SIZE_CHARS = 750
CHUNK_OVERLAP_CHARS = 150

# Retrieval & grounding configuration (calibrated empirically for nomic-embed-text task-prefixed cosines)
TOP_K_RETRIEVAL = 4
MIN_SIMILARITY_THRESHOLD = 0.65      # Single global threshold for Ordinary Baseline RAG
MIN_SIM_WITH_ONTOLOGY = 0.62         # Grounding threshold when an ontology concern matches
MIN_SIM_NO_ONTOLOGY = 0.72           # Stricter threshold when NO ontology concern matches (catches out-of-scope)
ONTOLOGY_BOOST_DOC = 0.10            # Boost for chunks belonging to ontology-recommended documents
ONTOLOGY_BOOST_CAT = 0.06            # Boost for chunks matching ontology concern category

# Namespace for RDF/OWL ontology
NB_NS = "http://northbridge.example/ontology/counselling#"

# Verified public crisis helplines (deterministic safety layer)
VERIFIED_CRISIS_HELPLINES = [
    {
        "region": "Sri Lanka",
        "service": "NIMH National Mental Health Helpline",
        "contact": "Call or text 1926 (24/7, free & confidential); Emergency: 119 (Police) / 1990 (Suwa Seriya Ambulance)",
    },
    {
        "region": "India",
        "service": "Tele-MANAS National Tele Mental Health Helpline",
        "contact": "Call 14416 (24/7, free & confidential)",
    },
    {
        "region": "United Kingdom",
        "service": "Samaritans",
        "contact": "Call 116 123 (24/7, free & confidential); Emergency: 999",
    },
    {
        "region": "United States & Canada",
        "service": "988 Suicide & Crisis Lifeline",
        "contact": "Call or text 988 (24/7, free & confidential); Emergency: 911",
    },
]
