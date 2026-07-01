"""
ingestion_agent.py - LLM-powered parser for unstructured ingestion text.

This module converts sentence-style input (news snippets, article paragraphs,
notes) into the structured payload expected by the ingestion pipeline.
"""

import json
import re
from typing import Any

from config import (
    LLM_MODEL,
    NODE_LABELS,
    RELATIONSHIP_TYPES,
)

_ALLOWED_SENTIMENTS = {"positive", "negative", "neutral"}
_LABEL_MAP = {label.lower(): label for label in NODE_LABELS}
_REL_MAP = {rel.upper(): rel for rel in RELATIONSHIP_TYPES}
_LABEL_OPTIONS = "|".join(NODE_LABELS)
_REL_OPTIONS = "|".join(RELATIONSHIP_TYPES)

INGESTION_AGENT_SYSTEM_PROMPT = f"""
You are an expert financial data-ingestion agent.

Task:
Convert the provided unstructured financial text into a JSON object that can be
ingested into a vector database and a Neo4j graph database.

Return format:
Return ONLY valid JSON. No markdown. No explanations.

JSON schema:
{{
  "events": [
    {{
      "text": "string",
      "entity": "string",
      "region": "string",
      "sentiment": "positive|negative|neutral",
      "industry": "string"
    }}
  ],
  "graph_edges": [
    {{
            "from_label": "{_LABEL_OPTIONS}",
      "from_name": "string",
            "rel": "{_REL_OPTIONS}",
            "to_label": "{_LABEL_OPTIONS}",
      "to_name": "string"
    }}
  ]
}}

Rules:
- Use only these node labels: {", ".join(NODE_LABELS)}.
- Use only these relationship types: {", ".join(RELATIONSHIP_TYPES)}.
- Sentiment must be one of: positive, negative, neutral.
- Include at least 1 event if the text has any financial signal.
- Keep event text concise, preserving the key risk/supply-chain signal.
- Include graph_edges only if relation can be inferred from the text.
- Do not invent entities that are unsupported by the text.
""".strip()


def _build_genai_client():
    try:
        from llm_synthesis import get_genai_client
        return get_genai_client()
    except Exception as exc:
        raise RuntimeError(
            "No Google API key found. Set GOOGLE_API_KEY to use agent parsing."
        ) from exc


def _strip_code_fences(text: str) -> str:
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```[a-zA-Z0-9_-]*\\s*", "", cleaned)
        cleaned = re.sub(r"\\s*```$", "", cleaned)
    return cleaned.strip()


def _extract_json_object(text: str) -> dict[str, Any]:
    """Extract and parse JSON from a model response."""
    cleaned = _strip_code_fences(text)

    try:
        parsed = json.loads(cleaned)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass

    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start != -1 and end != -1 and end > start:
        candidate = cleaned[start : end + 1]
        try:
            parsed = json.loads(candidate)
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError as exc:
            raise ValueError(f"Agent returned invalid JSON: {exc}") from exc

    raise ValueError("Agent response did not contain a valid JSON object.")


def _read_response_text(response: Any) -> str:
    text = getattr(response, "text", None)
    if text:
        return str(text).strip()

    candidates = getattr(response, "candidates", []) or []
    pieces: list[str] = []
    for candidate in candidates:
        content = getattr(candidate, "content", None)
        if not content:
            continue
        parts = getattr(content, "parts", []) or []
        for part in parts:
            part_text = getattr(part, "text", "")
            if part_text:
                pieces.append(str(part_text))

    return "\n".join(pieces).strip()


def _normalise_sentiment(raw_value: Any) -> str:
    sentiment = str(raw_value or "neutral").strip().lower()
    if sentiment not in _ALLOWED_SENTIMENTS:
        return "neutral"
    return sentiment


def _normalise_events(events: list[Any]) -> list[dict]:
    normalised: list[dict] = []

    for idx, event in enumerate(events):
        if not isinstance(event, dict):
            raise ValueError(f"Agent event at index {idx} is not an object.")

        text = str(event.get("text", "")).strip()
        if not text:
            continue

        entity_value = str(event.get("entity", "")).strip() or "Unknown"
        raw_entities = event.get("entities")
        entities: list[str] = []
        if isinstance(raw_entities, list):
            for item in raw_entities:
                value = str(item).strip()
                if value and value not in entities:
                    entities.append(value)
        if entity_value not in entities:
            entities.insert(0, entity_value)

        normalised.append(
            {
                "text": text,
                "entities": entities,
                "entity": entity_value,
                "region": str(event.get("region", "")).strip() or "Global",
                "sentiment": _normalise_sentiment(event.get("sentiment")),
                "industry": str(event.get("industry", "")).strip() or "general",
            }
        )

    if not normalised:
        raise ValueError("Agent could not extract any valid events from the text.")

    return normalised


def _normalise_label(raw_label: Any) -> str:
    label = str(raw_label or "").strip().lower()
    return _LABEL_MAP.get(label, "")


def _normalise_rel(raw_rel: Any) -> str:
    rel = str(raw_rel or "").strip().upper()
    return _REL_MAP.get(rel, "")


def _normalise_graph_edges(edges: list[Any]) -> list[dict]:
    normalised: list[dict] = []
    seen: set[tuple[str, str, str, str, str]] = set()

    for edge in edges:
        if not isinstance(edge, dict):
            continue

        from_label = _normalise_label(edge.get("from_label"))
        to_label = _normalise_label(edge.get("to_label"))
        rel = _normalise_rel(edge.get("rel"))
        from_name = str(edge.get("from_name", "")).strip()
        to_name = str(edge.get("to_name", "")).strip()

        if not (from_label and to_label and rel and from_name and to_name):
            continue

        key = (from_label, from_name, rel, to_label, to_name)
        if key in seen:
            continue

        seen.add(key)
        normalised.append(
            {
                "from_label": from_label,
                "from_name": from_name,
                "rel": rel,
                "to_label": to_label,
                "to_name": to_name,
            }
        )

    return normalised


def parse_unstructured_ingestion_text(source_text: str) -> dict:
    """Convert plain text into a validated ingestion payload."""
    if not source_text or not source_text.strip():
        raise ValueError("Source text cannot be empty.")
    if not LLM_MODEL:
        raise RuntimeError(
            "LLM_MODEL is not set. Add it in .env or export it before running agent parsing."
        )

    client = _build_genai_client()
    prompt = (
        f"{INGESTION_AGENT_SYSTEM_PROMPT}\n\n"
        "Input text to convert:\n"
        f"{source_text.strip()}\n"
    )

    try:
        response = client.models.generate_content(
            model=LLM_MODEL,
            contents=prompt,
        )
    except Exception as exc:
        raise RuntimeError(f"Agent parse request failed: {exc}") from exc

    response_text = _read_response_text(response)
    if not response_text:
        raise ValueError("Agent parse returned an empty response.")

    payload = _extract_json_object(response_text)

    events_raw = payload.get("events")
    if events_raw is None and "event" in payload:
        events_raw = [payload["event"]]

    if isinstance(events_raw, dict):
        events_raw = [events_raw]
    if not isinstance(events_raw, list):
        raise ValueError("Agent output must include 'events' as an array.")

    graph_edges_raw = payload.get("graph_edges", [])
    if isinstance(graph_edges_raw, dict):
        graph_edges_raw = [graph_edges_raw]
    if not isinstance(graph_edges_raw, list):
        raise ValueError("Agent output must include 'graph_edges' as an array.")

    return {
        "events": _normalise_events(events_raw),
        "graph_edges": _normalise_graph_edges(graph_edges_raw),
    }
