"""All project constants and environment-driven settings."""

import os

try:
    dotenv_module = __import__("dotenv")
    dotenv_module.load_dotenv()
except Exception:
    # dotenv is optional at runtime; exported env vars still work without it.
    pass

# ── Qdrant ──────────────────────────────────────────────────────────────────
QDRANT_HOST = "localhost"
QDRANT_PORT = 6333
QDRANT_COLLECTION = "financial_events"

# ── Neo4j ────────────────────────────────────────────────────────────────────
NEO4J_URI = "bolt://localhost:7687"
NEO4J_USER = "neo4j"
NEO4J_PASSWORD = "password"

# ── Embedding model ───────────────────────────────────────────────────────────
EMBEDDING_MODEL = "all-MiniLM-L6-v2"
EMBEDDING_DIM = 384

# ── LLM configuration ────────────────────────────────────────────────────────
LLM_MODEL = os.getenv("LLM_MODEL", "").strip()
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY", "").strip()

# Backward-compatible alias for ingestion modules.
INGESTION_AGENT_MODEL = LLM_MODEL
INGESTION_AGENT_TIMEOUT_SECONDS = 45

# ── Dataset-driven schema/seeding (FIRE) ─────────────────────────────────────
# Primary dataset path. Prefer local cleaned dataset when no env override is set.
FIRE_DATASET_PATH = os.getenv("FIRE_DATASET_PATH", "fire_train.cleaned.json").strip()

# Optional fallback path (for raw FIRE format or alternate local name).
FIRE_DATASET_FALLBACK_PATH = os.getenv("FIRE_DATASET_FALLBACK_PATH", "fire_train.json").strip()

# Optional location to save cleaned records (text/entities/relationships).
FIRE_CLEANED_OUTPUT_PATH = os.getenv("FIRE_CLEANED_OUTPUT_PATH", "").strip()

# Optional cap for vector seeding volume (0 means no cap).
DATASET_SEED_LIMIT = int(os.getenv("DATASET_SEED_LIMIT", "0") or "0")


_FALLBACK_NODE_LABELS = ["Company", "Commodity", "Country", "Industry"]
_FALLBACK_RELATIONSHIP_TYPES = [
    "SUPPLIES",
    "USES_RESOURCE",
    "COMPETES_WITH",
    "SUBSTITUTE_FOR",
    "SUBSIDIARY_OF",
]

_FALLBACK_SAMPLE_EVENTS = [
    {
        "text": "Chile lithium strike disrupts battery supply chain",
        "entities": ["Lithium"],
        "entity": "Lithium",
        "region": "Chile",
        "sentiment": "negative",
        "industry": "battery",
    },
    {
        "text": "Battery makers seek alternative suppliers amid lithium shortage",
        "entities": ["Lithium"],
        "entity": "Lithium",
        "region": "Global",
        "sentiment": "negative",
        "industry": "battery",
    },
    {
        "text": "Tesla reports Q3 earnings beat driven by strong EV demand",
        "entities": ["Tesla"],
        "entity": "Tesla",
        "region": "USA",
        "sentiment": "positive",
        "industry": "automotive",
    },
    {
        "text": "Nickel prices surge as Indonesia restricts ore exports",
        "entities": ["Nickel"],
        "entity": "Nickel",
        "region": "Indonesia",
        "sentiment": "negative",
        "industry": "mining",
    },
    {
        "text": "TSMC expands semiconductor capacity in Arizona plant",
        "entities": ["Semiconductor"],
        "entity": "Semiconductor",
        "region": "USA",
        "sentiment": "positive",
        "industry": "semiconductor",
    },
    {
        "text": "Auto manufacturers halt production due to chip shortage",
        "entities": ["Semiconductor"],
        "entity": "Semiconductor",
        "region": "Global",
        "sentiment": "negative",
        "industry": "automotive",
    },
    {
        "text": "Oil prices fall as OPEC increases production quotas",
        "entities": ["Oil"],
        "entity": "Oil",
        "region": "Middle East",
        "sentiment": "negative",
        "industry": "energy",
    },
    {
        "text": "Copper demand rises on global infrastructure spending boom",
        "entities": ["Copper"],
        "entity": "Copper",
        "region": "Global",
        "sentiment": "positive",
        "industry": "mining",
    },
    {
        "text": "Samsung expands EV battery manufacturing in South Korea",
        "entities": ["Battery"],
        "entity": "Battery",
        "region": "South Korea",
        "sentiment": "positive",
        "industry": "battery",
    },
    {
        "text": "Cobalt supply tightens as DRC mining output falls",
        "entities": ["Cobalt"],
        "entity": "Cobalt",
        "region": "DRC",
        "sentiment": "negative",
        "industry": "mining",
    },
]

_FALLBACK_SAMPLE_GRAPH_DATA = [
    {"from_label": "Commodity", "from_name": "Lithium", "rel": "SUPPLIES", "to_label": "Industry", "to_name": "Battery Manufacturing"},
    {"from_label": "Industry", "from_name": "Battery Manufacturing", "rel": "SUPPLIES", "to_label": "Industry", "to_name": "Electric Vehicles"},
    {"from_label": "Company", "from_name": "Tesla", "rel": "USES_RESOURCE", "to_label": "Commodity", "to_name": "Lithium"},
    {"from_label": "Country", "from_name": "Chile", "rel": "SUPPLIES", "to_label": "Commodity", "to_name": "Lithium"},
    {"from_label": "Company", "from_name": "BYD", "rel": "COMPETES_WITH", "to_label": "Company", "to_name": "Tesla"},
    {"from_label": "Commodity", "from_name": "Sodium", "rel": "SUBSTITUTE_FOR", "to_label": "Commodity", "to_name": "Lithium"},
    {"from_label": "Country", "from_name": "Indonesia", "rel": "SUPPLIES", "to_label": "Commodity", "to_name": "Nickel"},
    {"from_label": "Commodity", "from_name": "Nickel", "rel": "USES_RESOURCE", "to_label": "Industry", "to_name": "Stainless Steel"},
    {"from_label": "Commodity", "from_name": "Cobalt", "rel": "SUBSTITUTE_FOR", "to_label": "Commodity", "to_name": "Nickel"},
    {"from_label": "Company", "from_name": "TSMC", "rel": "SUPPLIES", "to_label": "Industry", "to_name": "Automotive"},
    {"from_label": "Company", "from_name": "Intel", "rel": "COMPETES_WITH", "to_label": "Company", "to_name": "TSMC"},
    {"from_label": "Commodity", "from_name": "Semiconductor", "rel": "SUPPLIES", "to_label": "Company", "to_name": "Tesla"},
    {"from_label": "Country", "from_name": "Taiwan", "rel": "SUPPLIES", "to_label": "Commodity", "to_name": "Semiconductor"},
    {"from_label": "Commodity", "from_name": "Oil", "rel": "SUPPLIES", "to_label": "Industry", "to_name": "Energy"},
    {"from_label": "Commodity", "from_name": "Natural Gas", "rel": "SUBSTITUTE_FOR", "to_label": "Commodity", "to_name": "Oil"},
]


def _resolve_dataset_paths() -> list[str]:
    paths: list[str] = []
    project_root = os.path.dirname(os.path.abspath(__file__))

    for candidate in [
        FIRE_DATASET_PATH,
        FIRE_DATASET_FALLBACK_PATH,
        "fire_train.cleaned.json",
        "fire_train.json",
    ]:
        if not candidate:
            continue

        candidate = candidate.strip()
        if not candidate:
            continue

        # Keep explicit absolute paths untouched.
        if os.path.isabs(candidate):
            normalized = os.path.normpath(candidate)
            if normalized not in paths:
                paths.append(normalized)
            continue

        # Relative candidates are tried from CWD and project root.
        for relative_root in [os.getcwd(), project_root]:
            normalized = os.path.normpath(os.path.join(relative_root, candidate))
            if normalized not in paths:
                paths.append(normalized)

    return paths


DATASET_LOAD_STATUS = "fallback"
DATASET_LOADED_PATH = ""
DATASET_LOAD_ERRORS: list[str] = []

NODE_LABELS = _FALLBACK_NODE_LABELS
RELATIONSHIP_TYPES = _FALLBACK_RELATIONSHIP_TYPES
SAMPLE_EVENTS = _FALLBACK_SAMPLE_EVENTS
SAMPLE_GRAPH_DATA = _FALLBACK_SAMPLE_GRAPH_DATA

try:
    from dataset_adapter import load_dataset_bundle, write_cleaned_dataset

    _dataset_bundle = None
    for _candidate_path in _resolve_dataset_paths():
        try:
            _dataset_bundle = load_dataset_bundle(
                _candidate_path,
                seed_limit=(DATASET_SEED_LIMIT or None),
            )
            DATASET_LOADED_PATH = _candidate_path
            break
        except Exception as exc:
            DATASET_LOAD_ERRORS.append(f"{_candidate_path}: {exc}")
            continue

    if _dataset_bundle:
        NODE_LABELS = _dataset_bundle["node_labels"]
        RELATIONSHIP_TYPES = _dataset_bundle["relationship_types"]
        SAMPLE_EVENTS = _dataset_bundle["sample_events"]
        SAMPLE_GRAPH_DATA = _dataset_bundle["sample_graph_data"]
        DATASET_LOAD_STATUS = "dataset"

        if FIRE_CLEANED_OUTPUT_PATH:
            write_cleaned_dataset(_dataset_bundle["cleaned_records"], FIRE_CLEANED_OUTPUT_PATH)
except Exception:
    # Keep fallback constants if dataset parsing/bootstrap fails.
    pass

# How many hops to traverse when expanding the graph from seed entities
GRAPH_TRAVERSAL_DEPTH = 2
MAX_CONTEXT_EDGES = 15