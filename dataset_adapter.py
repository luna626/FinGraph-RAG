"""Utilities for adapting FIRE-style relation datasets to project seed format."""

from __future__ import annotations

import json
import os
import re
from typing import Any


def _read_json_or_jsonl(path: str) -> list[dict[str, Any]]:
    """Read a dataset file that is either a JSON array/object or JSONL."""
    if not path:
        raise ValueError("Dataset path is empty.")
    if not os.path.exists(path):
        raise FileNotFoundError(f"Dataset file not found: {path}")

    with open(path, "r", encoding="utf-8") as f:
        raw = f.read().strip()

    if not raw:
        return []

    try:
        parsed = json.loads(raw)
        if isinstance(parsed, list):
            return [item for item in parsed if isinstance(item, dict)]
        if isinstance(parsed, dict):
            if isinstance(parsed.get("data"), list):
                return [item for item in parsed["data"] if isinstance(item, dict)]
            return [parsed]
    except json.JSONDecodeError:
        pass

    records: list[dict[str, Any]] = []
    for line in raw.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            parsed_line = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(parsed_line, dict):
            records.append(parsed_line)
    return records


def load_fire_records(path: str) -> list[dict[str, Any]]:
    """Public wrapper to load FIRE records from JSON/JSONL."""
    return _read_json_or_jsonl(path)


def _entity_text_from_span(tokens: list[str], entity: dict[str, Any]) -> str:
    """Best-effort fallback when an entity text field is missing."""
    start = entity.get("start")
    end = entity.get("end")
    if isinstance(start, int) and isinstance(end, int) and 0 <= start < end <= len(tokens):
        span_tokens = tokens[start:end]
        return " ".join(str(t) for t in span_tokens).strip()
    return ""


def clean_fire_records(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """
    Convert FIRE-style raw records into:
      - text
      - entities: [{id, text, type}]
      - relationships: [{head, tail, type}] where head/tail are entity IDs
    """
    cleaned: list[dict[str, Any]] = []

    for record in records:
        tokens_raw = record.get("tokens", [])
        tokens = [str(t) for t in tokens_raw if str(t).strip()]
        text = " ".join(tokens).strip()
        if not text:
            text = str(record.get("text", "")).strip()

        entities_raw = record.get("entities")
        if entities_raw is None:
            entities_raw = record.get("entity_mentions", [])
        if not isinstance(entities_raw, list):
            entities_raw = []

        entities: list[dict[str, str]] = []
        for idx, entity in enumerate(entities_raw):
            if not isinstance(entity, dict):
                continue
            entity_id = str(entity.get("id", f"e{idx}")).strip() or f"e{idx}"
            entity_text = str(entity.get("text", "")).strip()
            if not entity_text:
                entity_text = _entity_text_from_span(tokens, entity)
            entity_type = str(entity.get("type", "Entity")).strip() or "Entity"

            if not entity_text:
                continue
            entities.append(
                {
                    "id": entity_id,
                    "text": entity_text,
                    "type": entity_type,
                }
            )

        relationships: list[dict[str, str]] = []
        seen_relationships: set[tuple[str, str, str]] = set()
        entity_ids = [entity["id"] for entity in entities]

        def _append_relationship(head_value: Any, tail_value: Any, rel_type_value: Any) -> None:
            rel_type = str(rel_type_value or "RELATED_TO").strip() or "RELATED_TO"

            head_id = ""
            tail_id = ""

            if isinstance(head_value, int) and 0 <= head_value < len(entity_ids):
                head_id = entity_ids[head_value]
            elif isinstance(head_value, str) and head_value.strip() in entity_ids:
                head_id = head_value.strip()

            if isinstance(tail_value, int) and 0 <= tail_value < len(entity_ids):
                tail_id = entity_ids[tail_value]
            elif isinstance(tail_value, str) and tail_value.strip() in entity_ids:
                tail_id = tail_value.strip()

            if not head_id or not tail_id:
                return

            key = (head_id, tail_id, rel_type)
            if key in seen_relationships:
                return

            seen_relationships.add(key)
            relationships.append(
                {
                    "head": head_id,
                    "tail": tail_id,
                    "type": rel_type,
                }
            )

        # Raw FIRE format: relations/relation_mentions often reference entity indexes.
        relations_raw = record.get("relations")
        if relations_raw is None:
            relations_raw = record.get("relation_mentions", [])
        if isinstance(relations_raw, list):
            for rel in relations_raw:
                if not isinstance(rel, dict):
                    continue
                _append_relationship(rel.get("head"), rel.get("tail"), rel.get("type"))

        # Already-cleaned format: relationships may already use entity IDs.
        relationships_raw = record.get("relationships", [])
        if isinstance(relationships_raw, list):
            for rel in relationships_raw:
                if not isinstance(rel, dict):
                    continue
                _append_relationship(rel.get("head"), rel.get("tail"), rel.get("type"))

        if not text and not entities and not relationships:
            continue

        cleaned.append(
            {
                "text": text,
                "entities": entities,
                "relationships": relationships,
            }
        )

    return cleaned


def _neo4j_label(raw: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_]", "_", str(raw).strip())
    cleaned = re.sub(r"_+", "_", cleaned).strip("_")
    if not cleaned:
        cleaned = "Entity"
    if cleaned[0].isdigit():
        cleaned = f"T_{cleaned}"
    return cleaned


def _neo4j_relationship_type(raw: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_]", "_", str(raw).strip().upper())
    cleaned = re.sub(r"_+", "_", cleaned).strip("_")
    if not cleaned:
        cleaned = "RELATED_TO"
    if cleaned[0].isdigit():
        cleaned = f"R_{cleaned}"
    return cleaned


def build_seed_payloads(
    cleaned_records: list[dict[str, Any]],
    seed_limit: int | None = None,
) -> dict[str, Any]:
    """Derive NODE_LABELS, RELATIONSHIP_TYPES, SAMPLE_EVENTS, SAMPLE_GRAPH_DATA."""
    node_labels: set[str] = set()
    relationship_types: set[str] = set()

    sample_events: list[dict[str, Any]] = []
    sample_graph_data: list[dict[str, str]] = []

    seen_event_keys: set[tuple[str, tuple[str, ...]]] = set()
    seen_edge_keys: set[tuple[str, str, str, str, str]] = set()

    for record in cleaned_records:
        entities = record.get("entities", [])
        relationships = record.get("relationships", [])

        entity_map: dict[str, dict[str, str]] = {}
        entity_names: list[str] = []
        for entity in entities:
            if not isinstance(entity, dict):
                continue
            entity_id = str(entity.get("id", "")).strip()
            entity_text = str(entity.get("text", "")).strip()
            entity_type = str(entity.get("type", "Entity")).strip() or "Entity"
            if not entity_id or not entity_text:
                continue

            label = _neo4j_label(entity_type)
            node_labels.add(label)
            entity_map[entity_id] = {
                "text": entity_text,
                "type": label,
            }
            if entity_text not in entity_names:
                entity_names.append(entity_text)

        text = str(record.get("text", "")).strip()
        if text:
            event_key = (text, tuple(entity_names))
            if event_key not in seen_event_keys:
                seen_event_keys.add(event_key)
                sample_events.append(
                    {
                        "text": text,
                        "entities": entity_names,
                        # Backward-compatible scalar alias used by legacy UI snippets.
                        "entity": entity_names[0] if entity_names else "",
                        "region": "",
                        "sentiment": "neutral",
                        "industry": "",
                    }
                )

        for rel in relationships:
            if not isinstance(rel, dict):
                continue
            head_id = str(rel.get("head", "")).strip()
            tail_id = str(rel.get("tail", "")).strip()
            rel_type = _neo4j_relationship_type(rel.get("type", "RELATED_TO"))

            if head_id not in entity_map or tail_id not in entity_map:
                continue

            relationship_types.add(rel_type)
            head_entity = entity_map[head_id]
            tail_entity = entity_map[tail_id]

            edge = {
                "from_label": head_entity["type"],
                "from_name": head_entity["text"],
                "rel": rel_type,
                "to_label": tail_entity["type"],
                "to_name": tail_entity["text"],
            }
            edge_key = (
                edge["from_label"],
                edge["from_name"],
                edge["rel"],
                edge["to_label"],
                edge["to_name"],
            )
            if edge_key not in seen_edge_keys:
                seen_edge_keys.add(edge_key)
                sample_graph_data.append(edge)

    if seed_limit is not None and seed_limit > 0:
        sample_events = sample_events[:seed_limit]

    if not node_labels:
        node_labels = {"Entity"}
    if not relationship_types:
        relationship_types = {"RELATED_TO"}

    return {
        "node_labels": sorted(node_labels),
        "relationship_types": sorted(relationship_types),
        "sample_events": sample_events,
        "sample_graph_data": sample_graph_data,
    }


def load_dataset_bundle(dataset_path: str, seed_limit: int | None = None) -> dict[str, Any]:
    """Load dataset, clean records, and build graph/vector seeding payloads."""
    raw_records = _read_json_or_jsonl(dataset_path)
    cleaned_records = clean_fire_records(raw_records)
    seed_payload = build_seed_payloads(cleaned_records, seed_limit=seed_limit)
    seed_payload["cleaned_records"] = cleaned_records
    return seed_payload


def write_cleaned_dataset(cleaned_records: list[dict[str, Any]], output_path: str) -> None:
    """Write cleaned FIRE records (text/entities/relationships) to a JSON file."""
    if not output_path:
        raise ValueError("Output path is empty.")
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(cleaned_records, f, ensure_ascii=True, indent=2)
