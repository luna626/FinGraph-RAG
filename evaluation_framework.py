"""Evaluation framework for retrieval and graph-traversal quality.

This script evaluates the currently seeded dataset by:
1) Sampling random seeded articles from config.SAMPLE_EVENTS.
2) Generating a natural-language question per sampled article.
3) Running vector retrieval and computing retrieval metrics.
4) Running graph traversal from retrieved entities and computing:
   - seed-entity recall in related entities
   - relationship recall against expected graph edges touching source entities

Usage:
    python evaluation_framework.py
    python evaluation_framework.py --sample-size 50 --top-k 5 --seed 42
"""

from __future__ import annotations

import argparse
import random
import re
from statistics import mean

from config import SAMPLE_EVENTS, SAMPLE_GRAPH_DATA
from embeddings import get_embedding
from graph_store import get_driver as get_neo4j_driver, traverse
from vector_store import get_client as get_qdrant_client, init_collection, search


def _normalize_text(value: str) -> str:
    return " ".join(str(value).strip().split()).lower()


def _extract_entities_from_event(event: dict) -> list[str]:
    entities = event.get("entities")
    result: list[str] = []

    if isinstance(entities, list):
        for item in entities:
            candidate = str(item).strip()
            if candidate and candidate not in result:
                result.append(candidate)

    legacy_entity = str(event.get("entity", "")).strip()
    if legacy_entity and legacy_entity not in result:
        result.append(legacy_entity)

    return result


def _build_question(article_text: str, entities: list[str], rng: random.Random) -> str:
    templates = [
        "What are the supply-chain implications of: {article}?",
        "Which entities are most impacted in this event: {article}?",
        "Summarize the financial risk signal in this update: {article}",
        "How could this event propagate through connected industries: {article}?",
        "What relationships should analysts inspect for this report: {article}?",
    ]

    if entities:
        focus = entities[0]
        templates.extend(
            [
                "What downstream risks could emerge for {focus} based on this event: {article}?",
                "Which connected entities around {focus} should be monitored: {article}?",
            ]
        )

    template = rng.choice(templates)
    return template.format(article=article_text, focus=entities[0] if entities else "this entity")


def _edge_key(a: str, rel: str, b: str) -> tuple[str, str, str]:
    """Undirected normalization for relationship comparison."""
    left = str(a).strip()
    right = str(b).strip()
    relation = str(rel).strip().upper()
    pair = tuple(sorted([left, right]))
    return pair[0], relation, pair[1]


def _parse_relationship_string(rel_string: str) -> tuple[str, str, str] | None:
    # Example format: "Chile --[SUPPLIES]--> Lithium"
    match = re.match(r"^(.*?)\s*--\[(.*?)\]-->\s*(.*)$", rel_string.strip())
    if not match:
        return None
    return _edge_key(match.group(1), match.group(2), match.group(3))


def _expected_edge_keys_for_entities(source_entities: set[str]) -> set[tuple[str, str, str]]:
    expected: set[tuple[str, str, str]] = set()
    for edge in SAMPLE_GRAPH_DATA:
        from_name = str(edge.get("from_name", "")).strip()
        to_name = str(edge.get("to_name", "")).strip()
        rel = str(edge.get("rel", "")).strip().upper()
        if not from_name or not to_name or not rel:
            continue

        if from_name in source_entities or to_name in source_entities:
            expected.add(_edge_key(from_name, rel, to_name))

    return expected


def evaluate(sample_size: int, top_k: int, seed: int) -> dict:
    if not SAMPLE_EVENTS:
        raise RuntimeError("SAMPLE_EVENTS is empty. Seed data before running evaluation.")

    rng = random.Random(seed)
    actual_sample_size = min(sample_size, len(SAMPLE_EVENTS))
    sampled_events = rng.sample(SAMPLE_EVENTS, actual_sample_size)

    qdrant = get_qdrant_client()
    init_collection(qdrant)

    neo4j = get_neo4j_driver()

    retrieval_hits_at_1 = 0
    retrieval_hits_at_k = 0
    reciprocal_ranks: list[float] = []

    seed_entity_recalls: list[float] = []
    relationship_recalls: list[float] = []

    per_query_results: list[dict] = []

    for idx, event in enumerate(sampled_events, start=1):
        article_text = str(event.get("text", "")).strip()
        if not article_text:
            continue

        source_entities = _extract_entities_from_event(event)
        source_entity_set = set(source_entities)
        question = _build_question(article_text, source_entities, rng)

        query_vector = get_embedding(question)
        vector_results = search(qdrant, query_vector, top_k=top_k)

        target_text_norm = _normalize_text(article_text)
        ranked_texts = [_normalize_text(str(item.get("text", ""))) for item in vector_results]

        found_rank = None
        for rank, text_norm in enumerate(ranked_texts, start=1):
            if text_norm == target_text_norm:
                found_rank = rank
                break

        if found_rank == 1:
            retrieval_hits_at_1 += 1
        if found_rank is not None:
            retrieval_hits_at_k += 1
            reciprocal_ranks.append(1.0 / found_rank)
        else:
            reciprocal_ranks.append(0.0)

        # Seed entities for traversal are taken from retrieved payload entities.
        seed_entities_for_graph: set[str] = set()
        for item in vector_results:
            entities = item.get("entities")
            if isinstance(entities, list):
                for entity in entities:
                    candidate = str(entity).strip()
                    if candidate:
                        seed_entities_for_graph.add(candidate)
            legacy_entity = str(item.get("entity", "")).strip()
            if legacy_entity:
                seed_entities_for_graph.add(legacy_entity)

        graph_results = traverse(neo4j, sorted(seed_entities_for_graph))

        related_entities = set(str(entity).strip() for entity in graph_results.get("entities", []) if str(entity).strip())
        if source_entity_set:
            seed_entity_overlap = len(source_entity_set & related_entities)
            seed_entity_recall = seed_entity_overlap / len(source_entity_set)
            seed_entity_recalls.append(seed_entity_recall)
        else:
            seed_entity_recall = None

        expected_edge_keys = _expected_edge_keys_for_entities(source_entity_set)
        returned_edge_keys: set[tuple[str, str, str]] = set()
        for rel_string in graph_results.get("relationships", []):
            parsed = _parse_relationship_string(str(rel_string))
            if parsed is not None:
                returned_edge_keys.add(parsed)

        if expected_edge_keys:
            edge_overlap = len(expected_edge_keys & returned_edge_keys)
            relationship_recall = edge_overlap / len(expected_edge_keys)
            relationship_recalls.append(relationship_recall)
        else:
            relationship_recall = None

        per_query_results.append(
            {
                "query_id": idx,
                "question": question,
                "source_text": article_text,
                "source_entities": source_entities,
                "retrieval_found_rank": found_rank,
                "seed_entity_recall": seed_entity_recall,
                "relationship_recall": relationship_recall,
                "expected_relationship_count": len(expected_edge_keys),
                "returned_relationship_count": len(returned_edge_keys),
            }
        )

    total = len(per_query_results)
    summary = {
        "sample_size": total,
        "top_k": top_k,
        "recall_at_1": (retrieval_hits_at_1 / total) if total else 0.0,
        "recall_at_k": (retrieval_hits_at_k / total) if total else 0.0,
        "hit_rate_at_k": (retrieval_hits_at_k / total) if total else 0.0,
        "mrr_at_k": mean(reciprocal_ranks) if reciprocal_ranks else 0.0,
        "seed_entity_recall_avg": mean(seed_entity_recalls) if seed_entity_recalls else 0.0,
        "relationship_recall_avg": mean(relationship_recalls) if relationship_recalls else 0.0,
        "seed_entity_recall_coverage": len(seed_entity_recalls),
        "relationship_recall_coverage": len(relationship_recalls),
    }

    return {
        "summary": summary,
        "queries": per_query_results,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate retrieval and graph-traversal quality.")
    parser.add_argument("--sample-size", type=int, default=50, help="Number of random seeded articles to evaluate.")
    parser.add_argument("--top-k", type=int, default=5, help="Top-k retrieval cutoff for vector search.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducible sampling.")
    args = parser.parse_args()

    report = evaluate(sample_size=args.sample_size, top_k=args.top_k, seed=args.seed)

    print("=== Evaluation Summary ===")
    for key, value in report["summary"].items():
        print(f"{key}: {value}")

    print("\n=== First 5 Query Results ===")
    for row in report["queries"][:5]:
        print(row)


if __name__ == "__main__":
    main()
