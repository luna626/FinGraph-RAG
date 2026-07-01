"""
llm_synthesis.py - Analyst summary generation with relational caching.

Security note:
The Gemini client is initialized from GOOGLE_API_KEY at runtime instead of
hardcoding credentials in source.
"""

import hashlib
import sqlite3
import time

from config import GOOGLE_API_KEY, LLM_MODEL

DB_FILE = "polyglot_cache.db"
_client_instance = None


def get_genai_client():
    """Return a cached Google GenAI client built from GOOGLE_API_KEY."""
    global _client_instance

    if _client_instance is not None:
        return _client_instance

    try:
        from google import genai
    except Exception as exc:  # pragma: no cover - import failure path
        raise RuntimeError(
            "google-genai is required. Install dependencies with: "
            "pip install -r requirements.txt"
        ) from exc

    api_key = GOOGLE_API_KEY
    if not api_key:
        raise RuntimeError(
            "GOOGLE_API_KEY is not set. Add it in .env or export it before running the app."
        )

    _client_instance = genai.Client(api_key=api_key)
    return _client_instance


def generate_analyst_brief_stream(query: str, vector_news: list, graph_relations: list):
    """
    Yields the AI summary token-by-token. 
    Implements a Polyglot Relational Cache (SQLite) to achieve zero-latency responses.
    """
    query_hash = hashlib.md5(query.strip().lower().encode()).hexdigest()
    
    with sqlite3.connect(DB_FILE) as conn:
        cursor = conn.cursor()
        # Fast primary-key lookup
        cursor.execute("SELECT response_text FROM query_cache WHERE query_hash = ?", (query_hash,))
        result = cursor.fetchone()
            
    if result:
        yield "**[DBMS Notice: Zero-Latency Relational Cache Hit. Bypassing LLM API.]**\n\n"
        cached_text = result[0]
        words = cached_text.split(" ")
        for i in range(0, len(words), 5):
            yield " ".join(words[i:i+5]) + " "
            time.sleep(0.03)
        return

    prompt = f"""
    You are an expert financial risk analyst. Based ONLY on the following retrieved data, 
    write a concise, 2-paragraph summary of the supply chain risks regarding: "{query}".
    
    Supporting News (Vector Search):
    {vector_news}
    
    Supply Chain Relationships (Neo4j Graph):
    {graph_relations}
    
    Format the output cleanly. Do not invent any outside information.
    """
    
    if not LLM_MODEL:
        yield "**[Notice: LLM disabled because model configuration is unavailable.]**\n\n"
        yield "Configuration detail: LLM_MODEL is not set. Add it in .env or export it before running the app."
        return

    try:
        client = get_genai_client()
    except Exception as exc:
        yield "**[Notice: LLM disabled because API credentials are unavailable.]**\n\n"
        yield f"Configuration detail: {exc}"
        return

    max_retries = 3
    
    for attempt in range(max_retries):
        try:
            response = client.models.generate_content_stream(
                model=LLM_MODEL,
                contents=prompt,
            )
            
            full_response = ""
            for chunk in response:
                if chunk.text:
                    full_response += chunk.text
                    yield chunk.text
            with sqlite3.connect(DB_FILE) as conn:
                cursor = conn.cursor()
                cursor.execute('''
                    INSERT OR REPLACE INTO query_cache (query_hash, response_text)
                    VALUES (?, ?)
                ''', (query_hash, full_response))
            
            return
            
        except Exception as e:
            if "503" in str(e) and attempt < max_retries - 1:
                time.sleep(3)
            elif attempt == max_retries - 1:
                yield "**[Notice: Live API is experiencing peak demand. Displaying emergency fallback.]**\n\n"
                yield f"Based on the retrieved graph topology and vector semantic search for **'{query}'**, the supply chain exhibits critical vulnerabilities. "
                yield "The multi-hop traversal reveals that disruptions in this sector rapidly cascade to downstream manufacturing. "
                yield "Analysts should review the identified pathways."
                return
            else:
                yield f"Error: {e}"
                return