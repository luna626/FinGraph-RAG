"""Run benchmarking on benchmark_100_queries.csv.

Computes vector retrieval and graph traversal metrics for benchmark queries.

Outputs:
- benchmark_results_summary.json
- benchmark_results_per_query.csv

Usage:
    python benchmark_runner.py
    python benchmark_runner.py --csv benchmark_100_queries.csv --top-k 5 --limit 100
"""

from __future__ import annotations

import argparse
import csv
import json
import re
from pathlib import Path
from statistics import mean

from embeddings import get_embedding
from graph_store import get_driver as get_neo4j_driver, traverse
from vector_store import get_client as get_qdrant_client, init_collection, search


def _norm(text: str) -> str:
    return " ".join(str(text).strip().split()).lower()


def _load_benchmark_rows(csv_path: Path, limit: int | None = None) -> list[dict]:
    rows: list[dict] = []
    with csv_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows.append(row)
            if limit is not None and len(rows) >= limit:
                break
    return rows


def _load_cleaned_records(cleaned_path: Path) -> list[dict]:
    with cleaned_path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, list):
        raise ValueError(f"Expected list JSON in {cleaned_path}, got {type(data).__name__}")
    return [item for item in data if isinstance(item, dict)]


def _extract_seed_entities(vector_results: list[dict]) -> list[str]:
    seeds: list[str] = []
    seen: set[str] = set()
    for item in vector_results:
        entities = item.get("entities")
        if isinstance(entities, list):
            for ent in entities:
                candidate = str(ent).strip()
                if candidate and candidate not in seen:
                    seen.add(candidate)
                    seeds.append(candidate)
        legacy = str(item.get("entity", "")).strip()
        if legacy and legacy not in seen:
            seen.add(legacy)
            seeds.append(legacy)
    return seeds


def _parse_rel_string(rel_string: str) -> tuple[str, str, str] | None:
    match = re.match(r"^(.*?)\s*--\[(.*?)\]-->\s*(.*)$", str(rel_string).strip())
    if not match:
        return None
    src = match.group(1).strip()
    rel = match.group(2).strip().upper()
    dst = match.group(3).strip()
    if not src or not rel or not dst:
        return None
    return src, rel, dst


def _canonical_edge(src: str, rel: str, dst: str) -> tuple[str, str, str]:
    # Graph traversal is undirected in current query, normalize by endpoints.
    left, right = sorted([src.strip(), dst.strip()])
    return left, rel.strip().upper(), right


def _expected_from_record(record: dict) -> tuple[set[str], set[str], set[tuple[str, str, str]]]:
    entities_raw = record.get("entities", [])
    relationships_raw = record.get("relationships", [])

    id_to_text: dict[str, str] = {}
    entity_names: set[str] = set()
    for entity in entities_raw if isinstance(entities_raw, list) else []:
        if not isinstance(entity, dict):
            continue
        ent_id = str(entity.get("id", "")).strip()
        ent_text = str(entity.get("text", "")).strip()
        if ent_id and ent_text:
            id_to_text[ent_id] = ent_text
            entity_names.add(ent_text)

    relation_types: set[str] = set()
    edge_keys: set[tuple[str, str, str]] = set()
    for rel in relationships_raw if isinstance(relationships_raw, list) else []:
        if not isinstance(rel, dict):
            continue
        rel_type = str(rel.get("type", "")).strip().upper()
        head = str(rel.get("head", "")).strip()
        tail = str(rel.get("tail", "")).strip()
        if rel_type:
            relation_types.add(rel_type)
        if head in id_to_text and tail in id_to_text and rel_type:
            edge_keys.add(_canonical_edge(id_to_text[head], rel_type, id_to_text[tail]))

    return entity_names, relation_types, edge_keys


def run_benchmark(
    csv_path: Path,
    cleaned_path: Path,
    top_k: int,
    limit: int | None,
) -> dict:
    rows = _load_benchmark_rows(csv_path, limit=limit)
    cleaned_records = _load_cleaned_records(cleaned_path)

    qdrant = get_qdrant_client()
    init_collection(qdrant)
    neo4j = get_neo4j_driver()

    hits_at_1 = 0
    hits_at_k = 0
    rr_values: list[float] = []

    entity_recalls: list[float] = []
    rel_type_recalls: list[float] = []
    rel_edge_recalls: list[float] = []

    per_query: list[dict] = []

    for row in rows:
        query_id = str(row.get("query_id", "")).strip()
        query_text = str(row.get("query_text", "")).strip()
        gt_id_raw = str(row.get("ground_truth_article_id", "")).strip()
        preview_text = str(row.get("article_text_preview", "")).strip()

        if not query_text:
            continue

        gt_record = None
        gt_text = preview_text
        if gt_id_raw.isdigit():
            gt_idx = int(gt_id_raw)
            if 0 <= gt_idx < len(cleaned_records):
                gt_record = cleaned_records[gt_idx]
                gt_text = str(gt_record.get("text", "")).strip() or gt_text

        expected_entities, expected_rel_types, expected_rel_edges = (
            _expected_from_record(gt_record) if gt_record else (set(), set(), set())
        )

        query_vector = get_embedding(query_text)
        vector_results = search(qdrant, query_vector, top_k=top_k)

        gt_norm = _norm(gt_text)
        ranked_norm_texts = [_norm(str(item.get("text", ""))) for item in vector_results]

        found_rank = None
        for idx, candidate in enumerate(ranked_norm_texts, start=1):
            if not candidate:
                continue
            if candidate == gt_norm or gt_norm in candidate or candidate in gt_norm:
                found_rank = idx
                break

        if found_rank == 1:
            hits_at_1 += 1
        if found_rank is not None:
            hits_at_k += 1
            rr_values.append(1.0 / found_rank)
        else:
            rr_values.append(0.0)

        seeds = _extract_seed_entities(vector_results)
        graph_result = traverse(neo4j, seeds)

        returned_entities = {
            str(ent).strip()
            for ent in graph_result.get("entities", [])
            if str(ent).strip()
        }

        returned_rel_types: set[str] = set()
        returned_rel_edges: set[tuple[str, str, str]] = set()
        for rel_string in graph_result.get("relationships", []):
            parsed = _parse_rel_string(rel_string)
            if parsed is None:
                continue
            src, rel_type, dst = parsed
            returned_rel_types.add(rel_type)
            returned_rel_edges.add(_canonical_edge(src, rel_type, dst))

        entity_recall = None
        if expected_entities:
            entity_recall = len(expected_entities & returned_entities) / len(expected_entities)
            entity_recalls.append(entity_recall)

        rel_type_recall = None
        if expected_rel_types:
            rel_type_recall = len(expected_rel_types & returned_rel_types) / len(expected_rel_types)
            rel_type_recalls.append(rel_type_recall)

        rel_edge_recall = None
        if expected_rel_edges:
            rel_edge_recall = len(expected_rel_edges & returned_rel_edges) / len(expected_rel_edges)
            rel_edge_recalls.append(rel_edge_recall)

        per_query.append(
            {
                "query_id": query_id,
                "query_text": query_text,
                "ground_truth_article_id": gt_id_raw,
                "retrieval_found_rank": found_rank,
                "hit_at_1": 1 if found_rank == 1 else 0,
                "hit_at_k": 1 if found_rank is not None else 0,
                "reciprocal_rank": 0.0 if found_rank is None else (1.0 / found_rank),
                "expected_entity_count": len(expected_entities),
                "returned_entity_count": len(returned_entities),
                "entity_recall": entity_recall,
                "expected_relation_type_count": len(expected_rel_types),
                "returned_relation_type_count": len(returned_rel_types),
                "relationship_type_recall": rel_type_recall,
                "expected_relation_edge_count": len(expected_rel_edges),
                "returned_relation_edge_count": len(returned_rel_edges),
                "relationship_edge_recall": rel_edge_recall,
            }
        )

    n = len(per_query)
    summary = {
        "total_queries": n,
        "top_k": top_k,
        "retrieval_recall_at_1": 0.0 if n == 0 else (hits_at_1 / n),
        "retrieval_recall_at_k": 0.0 if n == 0 else (hits_at_k / n),
        "retrieval_mrr_at_k": 0.0 if not rr_values else mean(rr_values),
        "entity_recall_avg": 0.0 if not entity_recalls else mean(entity_recalls),
        "relationship_type_recall_avg": 0.0 if not rel_type_recalls else mean(rel_type_recalls),
        "relationship_edge_recall_avg": 0.0 if not rel_edge_recalls else mean(rel_edge_recalls),
        "entity_recall_coverage": len(entity_recalls),
        "relationship_type_recall_coverage": len(rel_type_recalls),
        "relationship_edge_recall_coverage": len(rel_edge_recalls),
    }

    return {
        "summary": summary,
        "per_query": per_query,
    }


def _write_outputs(report: dict, summary_path: Path, per_query_path: Path) -> None:
    summary_path.write_text(json.dumps(report["summary"], indent=2), encoding="utf-8")

    rows = report.get("per_query", [])
    if not rows:
        per_query_path.write_text("", encoding="utf-8")
        return

    headers = list(rows[0].keys())
    with per_query_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=headers)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark 100 queries on seeded dataset.")
    parser.add_argument("--csv", default="benchmark_100_queries.csv", help="Benchmark CSV path")
    parser.add_argument("--cleaned", default="fire_train.cleaned.json", help="Cleaned dataset JSON path")
    parser.add_argument("--top-k", type=int, default=5, help="Vector retrieval top-k")
    parser.add_argument("--limit", type=int, default=100, help="Max number of benchmark rows to run")
    parser.add_argument(
        "--summary-out",
        default="benchmark_results_summary.json",
        help="Summary JSON output path",
    )
    parser.add_argument(
        "--per-query-out",
        default="benchmark_results_per_query.csv",
        help="Per-query CSV output path",
    )
    args = parser.parse_args()

    report = run_benchmark(
        csv_path=Path(args.csv),
        cleaned_path=Path(args.cleaned),
        top_k=args.top_k,
        limit=args.limit,
    )
    _write_outputs(report, Path(args.summary_out), Path(args.per_query_out))

    print("=== Benchmark Summary ===")
    for key, value in report["summary"].items():
        print(f"{key}: {value}")
    print(f"summary_file: {args.summary_out}")
    print(f"per_query_file: {args.per_query_out}")


if __name__ == "__main__":
    main()
