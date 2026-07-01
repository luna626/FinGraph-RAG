"""
graph_store.py — Neo4j graph traversal and ACID-compliant ingestion logic.
"""

from neo4j import GraphDatabase

from config import (
    NEO4J_URI,
    NEO4J_USER,
    NEO4J_PASSWORD,
    GRAPH_TRAVERSAL_DEPTH,
    SAMPLE_GRAPH_DATA,
    NODE_LABELS,
    RELATIONSHIP_TYPES,
    MAX_CONTEXT_EDGES
)
_driver_instance = None

def get_driver():
    """Return a Singleton connected Neo4j driver instance to maintain the connection pool."""
    global _driver_instance
    if _driver_instance is None:
        _driver_instance = GraphDatabase.driver(NEO4J_URI, auth=(NEO4J_USER, NEO4J_PASSWORD))
    return _driver_instance

def initialize_schema(driver) -> int:
    """
    Enforces Data Integrity and B-Tree Indexing in Neo4j.
    Ensures no duplicate entity names exist and speeds up query execution.
    """
    with driver.session() as session:
        for label in NODE_LABELS:
            query = f"CREATE CONSTRAINT IF NOT EXISTS FOR (n:{label}) REQUIRE n.name IS UNIQUE"
            session.run(query)
        print("DBMS Schema initialized: Unique Constraints and Indexes verified.")
    return len(NODE_LABELS)

def _seed_transaction(tx):
    """
    The atomic transaction logic. If any merge fails, the entire block rolls back.
    """
    query = """
        MERGE (a:{from_label} {{name: $from_name}})
        MERGE (b:{to_label}   {{name: $to_name}})
        MERGE (a)-[:{rel}]->(b)
    """
    for edge in SAMPLE_GRAPH_DATA:
        cypher = query.format(
            from_label=edge["from_label"],
            to_label=edge["to_label"],
            rel=edge["rel"],
        )
        tx.run(cypher, from_name=edge["from_name"], to_name=edge["to_name"])

def seed_graph(driver) -> None:
    """
    Populate Neo4j using Managed Transactions for strict ACID compliance.
    """
    initialize_schema(driver)
    
    with driver.session() as session:
        session.execute_write(_seed_transaction)
        print("DBMS Ingestion complete: Transaction successfully committed.")


def _validate_edge(edge: dict) -> dict:
    """Validate graph ingestion payload against known labels/relationship types."""
    required_fields = ["from_label", "from_name", "rel", "to_label", "to_name"]
    for field in required_fields:
        if field not in edge:
            raise ValueError(f"Graph edge is missing required field: '{field}'")

    from_label = str(edge["from_label"]).strip()
    to_label = str(edge["to_label"]).strip()
    rel = str(edge["rel"]).strip()
    from_name = str(edge["from_name"]).strip()
    to_name = str(edge["to_name"]).strip()

    if from_label not in NODE_LABELS:
        raise ValueError(f"Invalid from_label '{from_label}'. Allowed: {NODE_LABELS}")
    if to_label not in NODE_LABELS:
        raise ValueError(f"Invalid to_label '{to_label}'. Allowed: {NODE_LABELS}")
    if rel not in RELATIONSHIP_TYPES:
        raise ValueError(f"Invalid rel '{rel}'. Allowed: {RELATIONSHIP_TYPES}")
    if not from_name or not to_name:
        raise ValueError("Graph edge names cannot be empty.")

    return {
        "from_label": from_label,
        "from_name": from_name,
        "rel": rel,
        "to_label": to_label,
        "to_name": to_name,
    }


def _upsert_edges_tx(tx, edges: list[dict]) -> dict:
    """Write validated edges in a single managed transaction."""
    nodes_created = 0
    relationships_created = 0

    query = """
        MERGE (a:{from_label} {{name: $from_name}})
        MERGE (b:{to_label}   {{name: $to_name}})
        MERGE (a)-[r:{rel}]->(b)
        RETURN id(r) AS relationship_id
    """

    for edge in edges:
        cypher = query.format(
            from_label=edge["from_label"],
            to_label=edge["to_label"],
            rel=edge["rel"],
        )
        summary = tx.run(
            cypher,
            from_name=edge["from_name"],
            to_name=edge["to_name"],
        ).consume()
        nodes_created += summary.counters.nodes_created
        relationships_created += summary.counters.relationships_created

    return {
        "processed": len(edges),
        "nodes_created": nodes_created,
        "relationships_created": relationships_created,
    }


def upsert_relationships(driver, edges: list[dict]) -> dict:
    """
    Upsert graph edges while enforcing constraints and allowed schema types.
    """
    constraints_verified = initialize_schema(driver)
    if not edges:
        return {
            "processed": 0,
            "nodes_created": 0,
            "relationships_created": 0,
            "constraints_verified": constraints_verified,
        }

    validated_edges = [_validate_edge(edge) for edge in edges]
    with driver.session() as session:
        stats = session.execute_write(_upsert_edges_tx, validated_edges)

    stats["constraints_verified"] = constraints_verified
    return stats


def _read_traversal_tx(tx, seeds, cypher_query):
    """Explicit read transaction logic to allow routing to Read Replicas."""
    return list(tx.run(cypher_query, seeds=seeds))

def traverse(driver, seed_entities: list[str]) -> dict:
    """
    Optimized multi-hop traversal using Top-1 Aggregation and Path Deduplication.
    Ensures context window efficiency by returning only the most direct paths.
    """
    if not seed_entities:
        return {"entities": [], "relationships": []}
    cypher = f"""MATCH (start)
        WHERE start.name IN $seeds
        
        // --- PHASE 1: Lightweight Node Discovery ---
        // Find connected nodes and calculate their minimum distance without storing massive path arrays
        MATCH path = (start)-[*1..{GRAPH_TRAVERSAL_DEPTH}]-(connected)
        WITH start, connected, min(length(path)) AS shortest_dist
        
        // Prune down to the top 15 entities BEFORE doing any heavy data extraction
        ORDER BY shortest_dist ASC
        LIMIT {MAX_CONTEXT_EDGES}
        
        // --- PHASE 2: Surgical Path Retrieval ---
        // Use Neo4j's native shortestPath engine only on the 15 winning nodes
        MATCH optimized_path = shortestPath((start)-[*1..{GRAPH_TRAVERSAL_DEPTH}]-(connected))
        
        RETURN
            start.name          AS start_name,
            [r IN relationships(optimized_path) | type(r)]  AS rel_types,
            [n IN nodes(optimized_path)         | n.name]   AS node_names,
            connected.name      AS end_name"""

    entities: set[str] = set(seed_entities)
    relationships: list[str] = []

    with driver.session() as session:
        results = session.execute_read(_read_traversal_tx, seed_entities, cypher)
        
        for record in results:
            for name in record["node_names"]:
                if name:
                    entities.add(name)
            node_names = [n for n in record["node_names"] if n]
            rel_types = record["rel_types"]
            for i, rel in enumerate(rel_types):
                if i < len(node_names) - 1:
                    rel_string = f"{node_names[i]} --[{rel}]--> {node_names[i + 1]}"
                    if rel_string not in relationships:
                        relationships.append(rel_string)

    return {
        "entities": sorted(entities),
        "relationships": relationships,
    }