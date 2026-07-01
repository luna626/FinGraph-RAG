"""
setup_db.py — Production Database Initialization Pipeline.

Run this script ONCE to configure the schemas, apply constraints, 
and seed the Polyglot databases before starting the application.
"""

import sqlite3
from vector_store import get_client as get_qdrant_client, init_collection
from graph_store import get_driver as get_neo4j_driver, seed_graph
from config import (
    DATASET_LOAD_STATUS,
    DATASET_LOADED_PATH,
    DATASET_LOAD_ERRORS,
    SAMPLE_EVENTS,
    SAMPLE_GRAPH_DATA,
)

DB_FILE = "polyglot_cache.db"

def init_sqlite():
    """
    Initializes the Relational SQLite database for semantic caching.
    Enforces a strict schema with a Primary Key and enables WAL mode.
    """
    print("Initializing SQLite Relational Cache...")
    with sqlite3.connect(DB_FILE) as conn:
        cursor = conn.cursor()
        cursor.execute('PRAGMA journal_mode=WAL;')
        
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS query_cache (
                query_hash TEXT PRIMARY KEY,
                response_text TEXT,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        ''')
        conn.commit()
    print("SQLite Cache initialized with WAL concurrency mode.")

def main():
    print("Starting DBMS Production Setup Pipeline...\n")
    print(
        "Dataset source:",
        DATASET_LOADED_PATH if DATASET_LOAD_STATUS == "dataset" else "fallback sample data",
    )
    if DATASET_LOAD_STATUS != "dataset" and DATASET_LOAD_ERRORS:
        print("Dataset load attempts failed:")
        for error in DATASET_LOAD_ERRORS:
            print(" -", error)
    print(
        f"Planned seed sizes -> events: {len(SAMPLE_EVENTS)}, graph_edges: {len(SAMPLE_GRAPH_DATA)}\n"
    )
    print("Initializing Qdrant Vector Database...")
    qdrant = get_qdrant_client()
    init_collection(qdrant, reseed=True)
    print("Qdrant Collection initialized and seeded.\n")
    print("Initializing Neo4j Graph Database...")
    neo4j = get_neo4j_driver()
    seed_graph(neo4j)
    print("\n")
    init_sqlite()

    print("All databases successfully configured and seeded!")
    print("You can now run: streamlit run app.py")

if __name__ == "__main__":
    main()