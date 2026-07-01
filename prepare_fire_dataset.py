"""Clean FIRE dataset into text/entities/relationships JSON for seeding."""

from __future__ import annotations

import argparse
import json

from dataset_adapter import clean_fire_records, _read_json_or_jsonl


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare FIRE dataset for FinancialGraphRag.")
    parser.add_argument("--input", required=True, help="Path to fire_train.json (JSON or JSONL).")
    parser.add_argument(
        "--output",
        required=True,
        help="Path to output cleaned JSON file.",
    )
    args = parser.parse_args()

    raw_records = _read_json_or_jsonl(args.input)
    cleaned_records = clean_fire_records(raw_records)

    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(cleaned_records, f, ensure_ascii=True, indent=2)

    print(f"Loaded records: {len(raw_records)}")
    print(f"Cleaned records: {len(cleaned_records)}")
    print(f"Wrote cleaned file: {args.output}")


if __name__ == "__main__":
    main()
