"""
main.py — Query orchestration pipeline.

This is the core of the system.  It wires together:
  1. Embedding generation
  2. Qdrant vector similarity search
  3. Entity extraction from vector results
  4. Neo4j multi-hop graph traversal
  5. Structured result assembly

Call `enhance_query(query_text)` to run the full pipeline and receive a
structured dict that can be displayed in the Streamlit UI or consumed by any
other client.

Usage (command line):
    python main.py "lithium supply disruption"
"""

import json
import re
import sys
import uuid
from embeddings import get_embedding
from vector_store import get_client as get_qdrant_client, init_collection, search, upsert_events, upsert_chunk
from graph_store import get_driver as get_neo4j_driver, seed_graph, traverse, upsert_relationships
from ingestion_agent import parse_unstructured_ingestion_text


def _extract_entities_heuristic(text: str, max_entities: int = 12) -> list[str]:
    """Extract lightweight entity candidates from raw text without LLM calls."""
    # Capture title-cased and all-caps tokens (e.g., company names, acronyms).
    matches = re.findall(r"\b(?:[A-Z][a-zA-Z0-9&.-]{2,}|[A-Z]{2,})\b", text)
    entities: list[str] = []
    seen: set[str] = set()
    for match in matches:
        value = str(match).strip()
        key = value.lower()
        if value and key not in seen:
            seen.add(key)
            entities.append(value)
        if len(entities) >= max_entities:
            break
    return entities


def _fallback_parse_chunk(chunk_text: str) -> dict:
    """Build a minimal parse payload when the LLM agent is unavailable."""
    entities = _extract_entities_heuristic(chunk_text)
    primary = entities[0] if entities else "Unknown"
    return {
        "events": [
            {
                "text": chunk_text,
                "entities": entities,
                "entity": primary,
                "region": "Global",
                "sentiment": "neutral",
                "industry": "general",
            }
        ],
        "graph_edges": [],
    }


def ingest_payload(payload: dict) -> dict:
    """
    Ingest user-provided text payload into Qdrant and Neo4j.

    Accepted payload formats:
      - {"event": {...}, "graph_edges": [...]}
      - {"events": [...], "graph_edges": [...]}
    """
    if not isinstance(payload, dict):
        raise ValueError("Payload must be a JSON object.")

    events: list[dict] = []
    if "event" in payload:
        if not isinstance(payload["event"], dict):
            raise ValueError("'event' must be a JSON object.")
        events.append(payload["event"])

    if "events" in payload:
        if not isinstance(payload["events"], list):
            raise ValueError("'events' must be a JSON array.")
        events.extend(payload["events"])

    graph_edges = payload.get("graph_edges", [])
    if graph_edges is None:
        graph_edges = []
    if not isinstance(graph_edges, list):
        raise ValueError("'graph_edges' must be a JSON array.")

    for idx, event in enumerate(events):
        if not isinstance(event, dict):
            raise ValueError(f"Event at index {idx} must be a JSON object.")

    for idx, edge in enumerate(graph_edges):
        if not isinstance(edge, dict):
            raise ValueError(f"Graph edge at index {idx} must be a JSON object.")

    if not events and not graph_edges:
        raise ValueError("Provide at least one 'event'/'events' entry or one graph edge.")

    qdrant = get_qdrant_client()
    init_collection(qdrant)
    event_ids = upsert_events(qdrant, events) if events else []

    neo4j = get_neo4j_driver()
    graph_stats = upsert_relationships(neo4j, graph_edges)

    return {
        "ingested_events": len(event_ids),
        "event_ids": event_ids,
        "graph_edges_processed": graph_stats["processed"],
        "graph_nodes_created": graph_stats["nodes_created"],
        "graph_relationships_created": graph_stats["relationships_created"],
        "constraints_verified": graph_stats["constraints_verified"],
    }


def ingest_payload_text(payload_text: str) -> dict:
    """Parse JSON text and route to the ingestion pipeline."""
    if not payload_text or not payload_text.strip():
        raise ValueError("Ingestion text cannot be empty.")

    try:
        payload = json.loads(payload_text)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid JSON payload: {exc}") from exc

    return ingest_payload(payload)


def parse_plain_text_to_payload(source_text: str) -> dict:
    """Use the ingestion agent to convert plain text into schema-aligned JSON."""
    return parse_unstructured_ingestion_text(source_text)


def ingest_plain_text(source_text: str) -> dict:
    """Parse plain text with the agent and ingest the resulting payload."""
    payload = parse_plain_text_to_payload(source_text)
    result = ingest_payload(payload)
    result["parsed_payload"] = payload
    return result


def ingest_document_text(text: str) -> dict:
    """
    Chunk a plain-text document, process each chunk through the LLM ingestion
    agent, and store results in Qdrant (per chunk) and Neo4j (deduplicated edges).

    Pipeline
    --------
    1. Generate a UUID document_id.
    2. Call chunk_document(text) to split the document into semantic chunks.
    3. For each chunk, call parse_unstructured_ingestion_text(chunk) — the
       existing LLM agent — to extract events and graph_edges.
    4. Attach document_id / chunk_id metadata to every event.
    5. Store each chunk as a single Qdrant point (upsert_chunk).
    6. Deduplicate all graph_edges across chunks and upsert into Neo4j.

    Parameters
    ----------
    text : str
        Full document text (e.g. the content of an uploaded .txt file).

    Returns
    -------
    dict with keys:
        document_id   – UUID for this ingestion run
        num_chunks    – number of chunks produced
        total_events  – total events extracted across all chunks
        total_edges   – total unique graph edges stored in Neo4j
    """
    from chunking import chunk_document

    if not text or not text.strip():
        raise ValueError("Document text cannot be empty.")

    document_id = str(uuid.uuid4())
    chunks = chunk_document(text)

    if not chunks:
        raise ValueError("Chunking produced no output for the provided text.")

    qdrant = get_qdrant_client()
    init_collection(qdrant)

    all_events: list[dict] = []
    all_graph_edges: list[dict] = []

    for chunk_index, chunk_text in enumerate(chunks):
        chunk_id = f"{document_id}_{chunk_index}"

        # Prefer LLM extraction, but keep ingestion resilient with heuristic fallback.
        try:
            parsed = parse_unstructured_ingestion_text(chunk_text)
        except Exception:
            parsed = _fallback_parse_chunk(chunk_text)

        events: list[dict] = parsed.get("events", [])
        graph_edges: list[dict] = parsed.get("graph_edges", [])

        # Attach document / chunk metadata to each event
        enriched_events: list[dict] = []
        for event in events:
            enriched = dict(event)
            enriched["document_id"] = document_id
            enriched["chunk_id"] = chunk_id
            enriched_events.append(enriched)

        # Collect unique entity names from this chunk's events
        chunk_entity_list: list[str] = []
        seen_entities: set[str] = set()
        for ev in enriched_events:
            raw_entities = ev.get("entities")
            if isinstance(raw_entities, list):
                for name in raw_entities:
                    val = str(name).strip()
                    if val and val not in seen_entities:
                        seen_entities.add(val)
                        chunk_entity_list.append(val)
            # Legacy alias: older ingestion payloads may only populate 'entity'
            # (singular) rather than the preferred 'entities' list.
            legacy = str(ev.get("entity", "")).strip()
            if legacy and legacy not in seen_entities:
                seen_entities.add(legacy)
                chunk_entity_list.append(legacy)

        # Store the chunk as a single Qdrant point
        upsert_chunk(
            client=qdrant,
            chunk_text=chunk_text,
            document_id=document_id,
            chunk_id=chunk_id,
            chunk_index=chunk_index,
            entities=chunk_entity_list,
            events=enriched_events,
            graph_edges=graph_edges,
        )

        all_events.extend(enriched_events)
        all_graph_edges.extend(graph_edges)

    # Deduplicate graph edges before Neo4j insertion
    seen_edge_keys: set[tuple] = set()
    unique_edges: list[dict] = []
    for edge in all_graph_edges:
        key = (
            edge.get("from_label", ""),
            edge.get("from_name", ""),
            edge.get("rel", ""),
            edge.get("to_label", ""),
            edge.get("to_name", ""),
        )
        if key not in seen_edge_keys:
            seen_edge_keys.add(key)
            unique_edges.append(edge)

    neo4j = get_neo4j_driver()
    upsert_relationships(neo4j, unique_edges)

    return {
        "document_id": document_id,
        "num_chunks": len(chunks),
        "total_events": len(all_events),
        "total_edges": len(unique_edges),
    }


def enhance_query(query_text: str, top_k: int = 5) -> dict:
    """
    Full pipeline: query → embedding → vector search → graph traversal → result.

    Parameters
    ----------
    query_text : str
        The natural-language query entered by the analyst.
    top_k : int
        Number of similar financial events to retrieve from Qdrant.

    Returns
    -------
    dict with keys:
        query            – original query text
        similar_events   – list of similar historical events with scores
        related_entities – unique entity names from vector + graph results
        relationships    – graph relationship strings
        supporting_news  – news snippets from the vector search results
    """

    # ── Step 1: Embed the query ────────────────────────────────────────────────
    # Convert the raw query string into a dense vector so Qdrant can measure
    # semantic similarity against stored financial event embeddings.
    query_vector = get_embedding(query_text)

    # ── Step 2: Vector similarity search ──────────────────────────────────────
    # Qdrant ranks the stored events by cosine similarity to the query vector
    # and returns the top-k most relevant historical events.
    qdrant = get_qdrant_client()
    vector_results = search(qdrant, query_vector, top_k=top_k)

    # ── Step 3: Extract seed entities from vector results ─────────────────────
    # Vector payloads now store an entities list. Fall back to scalar entity for
    # backward compatibility with older points.
    seed_entity_set: set[str] = set()
    for result in vector_results:
        entities = result.get("entities")
        if isinstance(entities, list):
            for entity_name in entities:
                value = str(entity_name).strip()
                if value:
                    seed_entity_set.add(value)
            continue

        legacy_entity = str(result.get("entity", "")).strip()
        if legacy_entity:
            seed_entity_set.add(legacy_entity)

    seed_entities = sorted(seed_entity_set)

    # ── Step 4: Multi-hop graph traversal ─────────────────────────────────────
    # Starting from the seed entities, follow relationships in Neo4j up to
    # GRAPH_TRAVERSAL_DEPTH hops.  This surfaces suppliers, competitors,
    # substitutes, and downstream companies that a text search alone would miss.
    neo4j = get_neo4j_driver()
    graph_results = traverse(neo4j, seed_entities)
    vector_entities: list[str] = []
    for result in vector_results:
        entities = result.get("entities")
        if isinstance(entities, list):
            vector_entities.extend([str(item).strip() for item in entities if str(item).strip()])
            continue
        legacy_entity = str(result.get("entity", "")).strip()
        if legacy_entity:
            vector_entities.append(legacy_entity)

    all_entities = sorted(set(vector_entities + graph_results["entities"]))

    supporting_news = [r["text"] for r in vector_results if r.get("text")]
    optimized_relationships = graph_results["relationships"]

    from llm_synthesis import generate_analyst_brief_stream
    
    print("Initializing LLM stream...")
    analyst_summary_generator = generate_analyst_brief_stream(
        query_text, 
        supporting_news, 
        optimized_relationships
    )

    return {
        "query": query_text,
        "similar_events": vector_results,
        "related_entities": all_entities,
        "relationships": optimized_relationships,
        "supporting_news": supporting_news,
        "analyst_summary": analyst_summary_generator
    }


# ── CLI entry point ────────────────────────────────────────────────────────────
if __name__ == "__main__":
    query = " ".join(sys.argv[1:]) if len(sys.argv) > 1 else "lithium supply disruption"

    result = enhance_query(query)
    print(json.dumps(result, indent=2))

