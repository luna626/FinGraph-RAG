"""
vector_store.py — Qdrant similarity search logic.

Responsibilities:
  1. Initialise the Qdrant collection (create if it doesn't exist).
  2. Load sample financial-event documents into the collection.
  3. Search the collection by embedding similarity and return the top-k results.

The payload stored alongside each vector contains metadata fields (entity,
region, sentiment, industry) that are later used as seed nodes for Neo4j
graph traversal.
"""

import json
import uuid

from qdrant_client import QdrantClient
from qdrant_client.http.models import (
    Distance,
    VectorParams,
    PointStruct,
)

from config import (
    QDRANT_HOST,
    QDRANT_PORT,
    QDRANT_COLLECTION,
    EMBEDDING_DIM,
    SAMPLE_EVENTS,
)
from embeddings import get_embedding, get_embeddings_batch


def get_client() -> QdrantClient:
    """Return a connected Qdrant client."""
    return QdrantClient(host=QDRANT_HOST, port=QDRANT_PORT)


def init_collection(client: QdrantClient, reseed: bool = False) -> None:
    """
    Create the Qdrant collection if it does not already exist, then load the
    sample financial-event documents so the system works out-of-the-box.
    """
    existing = [c.name for c in client.get_collections().collections]
    collection_exists = QDRANT_COLLECTION in existing

    if not collection_exists:
        # Create collection with cosine similarity (suitable for normalised vectors)
        client.create_collection(
            collection_name=QDRANT_COLLECTION,
            vectors_config=VectorParams(size=EMBEDDING_DIM, distance=Distance.COSINE),
        )
    elif not reseed:
        return  # already initialised — nothing to do

    texts = [e["text"] for e in SAMPLE_EVENTS]
    vectors = get_embeddings_batch(texts)

    # Build Qdrant point objects — id, vector, and metadata payload
    points = [
        PointStruct(id=i, vector=vectors[i], payload=SAMPLE_EVENTS[i])
        for i in range(len(SAMPLE_EVENTS))
    ]

    client.upsert(collection_name=QDRANT_COLLECTION, points=points)


def _normalise_event_payload(event: dict) -> dict:
    """Validate and normalise event payload fields before embedding/upsert."""
    if not isinstance(event, dict):
        raise ValueError("Each event must be a JSON object.")

    text = str(event.get("text", "")).strip()
    if not text:
        raise ValueError("Each event must include a non-empty 'text' field.")

    raw_entities = event.get("entities")
    entities: list[str] = []
    if isinstance(raw_entities, list):
        for item in raw_entities:
            value = str(item).strip()
            if value and value not in entities:
                entities.append(value)

    legacy_entity = str(event.get("entity", "")).strip()
    if legacy_entity and legacy_entity not in entities:
        entities.append(legacy_entity)

    return {
        "text": text,
        "entities": entities,
        "entity": entities[0] if entities else "",
        "region": str(event.get("region", "")).strip(),
        "sentiment": str(event.get("sentiment", "neutral")).strip() or "neutral",
        "industry": str(event.get("industry", "")).strip(),
    }


def _event_point_id(payload: dict) -> str:
    """Create a deterministic UUID so re-ingesting the same payload updates it."""
    canonical = json.dumps(payload, sort_keys=True, ensure_ascii=True)
    return str(uuid.uuid5(uuid.NAMESPACE_DNS, canonical))


def upsert_events(client: QdrantClient, events: list[dict]) -> list[str]:
    """
    Upsert one or more event payloads into Qdrant and return their point IDs.
    """
    if not events:
        return []

    init_collection(client)

    payloads = [_normalise_event_payload(event) for event in events]
    vectors = get_embeddings_batch([p["text"] for p in payloads])
    point_ids = [_event_point_id(payload) for payload in payloads]

    points = [
        PointStruct(id=point_ids[i], vector=vectors[i], payload=payloads[i])
        for i in range(len(payloads))
    ]
    client.upsert(collection_name=QDRANT_COLLECTION, points=points)
    return point_ids


def upsert_event(client: QdrantClient, event: dict) -> str:
    """Convenience wrapper for ingesting a single event."""
    return upsert_events(client, [event])[0]


def upsert_chunk(
    client: QdrantClient,
    chunk_text: str,
    document_id: str,
    chunk_id: str,
    chunk_index: int,
    entities: list[str],
    events: list[dict],
    graph_edges: list[dict],
) -> str:
    """
    Upsert a document chunk into Qdrant with full metadata payload.

    The point ID is a deterministic UUID derived from
    ``<document_id>_<chunk_index>`` so re-ingesting the same chunk is
    idempotent.

    Returns
    -------
    str
        The Qdrant point ID for the upserted chunk.
    """
    init_collection(client)

    point_id = str(uuid.uuid5(uuid.NAMESPACE_DNS, f"{document_id}_{chunk_index}"))
    vector = get_embedding(chunk_text)

    payload: dict = {
        "document_id": document_id,
        "chunk_id": chunk_id,
        "chunk_index": chunk_index,
        "text": chunk_text,
        "entities": entities,
        "events": events,
        "graph_edges": graph_edges,
        "source": "txt_upload",
    }

    client.upsert(
        collection_name=QDRANT_COLLECTION,
        points=[PointStruct(id=point_id, vector=vector, payload=payload)],
    )
    return point_id


def search(client: QdrantClient, query_vector: list[float], top_k: int = 5) -> list[dict]:
    """
    Perform a vector similarity search against the financial-events collection.

    Returns a list of result dicts, each containing:
      - score  : ANN similarity score (0–1, higher is more similar)
      - text   : the original event text
            - entities : list of extracted entities for this event
            - entity : primary entity alias (first item of entities)
      - region : geographic region
      - sentiment : positive / negative / neutral
      - industry  : industry sector
    """
    if hasattr(client, "search"):
        results = client.search(
            collection_name=QDRANT_COLLECTION,
            query_vector=query_vector,
            limit=top_k,
            with_payload=True,
        )
    else:
        response = client.query_points(
            collection_name=QDRANT_COLLECTION,
            query=query_vector,
            limit=top_k,
            with_payload=True,
        )
        results = response.points if hasattr(response, "points") else response

    formatted = []
    for hit in results:
        payload = hit.payload or {}
        payload_entities = payload.get("entities")
        entities: list[str] = []
        if isinstance(payload_entities, list):
            entities = [str(item).strip() for item in payload_entities if str(item).strip()]

        payload_entity = str(payload.get("entity", "")).strip()
        if payload_entity and payload_entity not in entities:
            entities.append(payload_entity)

        formatted.append(
            {
                "score": round(hit.score, 4),
                "text": payload.get("text", ""),
                "entities": entities,
                "entity": entities[0] if entities else "",
                "region": payload.get("region", ""),
                "sentiment": payload.get("sentiment", ""),
                "industry": payload.get("industry", ""),
            }
        )
    return formatted
