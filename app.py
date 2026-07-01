"""
app.py — Streamlit frontend for the FinTech Graph + Vector Query Enhancement Engine.

How to run:
    streamlit run app.py

The UI lets analysts type a natural-language query (e.g. "lithium supply
disruption") and immediately see:
  - Similar historical financial events retrieved from Qdrant
  - Related entities surfaced by graph traversal in Neo4j
  - Supply-chain relationships discovered during traversal
  - Supporting news snippets
"""

import json
import os

# Avoid noisy optional-transformers watcher imports (torchvision) in Streamlit.
os.environ.setdefault("STREAMLIT_SERVER_FILE_WATCHER_TYPE", "none")

import streamlit as st

from main import (
    enhance_query,
    ingest_payload_text,
    ingest_plain_text,
    parse_plain_text_to_payload,
    ingest_document_text,
)
from config import NODE_LABELS, RELATIONSHIP_TYPES

DEFAULT_INGESTION_PAYLOAD = {
    "event": {
        "text": "Lithium refinery shutdown in Chile raises EV battery risk",
        "entities": ["Lithium", "Chile", "Tesla"],
        "entity": "Lithium",
        "region": "Chile",
        "sentiment": "negative",
        "industry": "battery"
    },
    "graph_edges": [
        {
            "from_label": "Country",
            "from_name": "Chile",
            "rel": "SUPPLIES",
            "to_label": "Commodity",
            "to_name": "Lithium"
        },
        {
            "from_label": "Company",
            "from_name": "Tesla",
            "rel": "USES_RESOURCE",
            "to_label": "Commodity",
            "to_name": "Lithium"
        }
    ]
}

DEFAULT_ARTICLE_TEXT = (
    "Chile's largest lithium refinery halted output after labor strikes, "
    "tightening supply for battery manufacturers globally. Tesla and other EV "
    "makers signaled procurement risk and started evaluating sodium-based alternatives."
)

# ── Page configuration ────────────────────────────────────────────────────────
st.set_page_config(
    page_title="FinancialGraphRag",
    page_icon="📈",
    layout="wide",
)

st.title("📈 FinTech Graph + Vector Query Enhancement Engine")
st.caption(
    "Analyze queries in the first tab, or ingest new text-driven financial "
    "events and graph relationships in the second tab."
)

analysis_tab, ingestion_tab = st.tabs(["🔍 Analyze Query", "📥 Ingest Data"])

with analysis_tab:
    # ── Query input ───────────────────────────────────────────────────────────
    query = st.text_input(
        label="Query",
        placeholder="e.g. lithium supply disruption, nickel shortage, semiconductor crisis",
        key="query_input",
    )

    run_button = st.button("🔍 Analyze", type="primary", key="analyze_button")

    # ── Example queries for quick testing ─────────────────────────────────────
    with st.expander("💡 Example queries"):
        st.markdown(
            "- `lithium supply disruption`\n"
            "- `impact of nickel shortage`\n"
            "- `companies affected by semiconductor shortage`\n"
            "- `oil price decline`\n"
            "- `EV battery supply chain`"
        )

    # ── Run pipeline when button is clicked ───────────────────────────────────
    if run_button and query.strip():
        with st.spinner("Running vector search + graph traversal…"):
            try:
                result = enhance_query(query.strip())
            except Exception as exc:  # surface connection errors clearly
                st.error(f"Pipeline error: {exc}")
                st.stop()

        st.success("Analysis complete!")
        st.subheader("AI Analyst Brief")
        summary_generator = result.get("analyst_summary", "")
        if summary_generator:
            st.write_stream(summary_generator)
        else:
            st.warning("No summary generated.")
        # Layout: two columns for a balanced dashboard feel
        col_left, col_right = st.columns(2)

        # ── Similar financial events (from Qdrant) ─────────────────────────
        with col_left:
            st.subheader("🔎 Similar Financial Events")
            events = result.get("similar_events", [])
            if events:
                for ev in events:
                    sentiment_icon = (
                        "🟢" if ev["sentiment"] == "positive"
                        else "🔴" if ev["sentiment"] == "negative"
                        else "🟡"
                    )
                    entities = ev.get("entities") if isinstance(ev.get("entities"), list) else []
                    if not entities and ev.get("entity"):
                        entities = [str(ev.get("entity"))]
                    entity_label = ", ".join(entities) if entities else "Unknown"
                    st.markdown(
                        f"**Score {ev['score']:.2f}** {sentiment_icon} "
                        f"`{entity_label}` · {ev['region']} · _{ev['industry']}_\n\n"
                        f"> {ev['text']}"
                    )
                    st.divider()
            else:
                st.info("No similar events found.")

        # ── Related entities (merged from vector + graph) ──────────────────
        with col_right:
            st.subheader("🏷️ Related Entities")
            entities = result.get("related_entities", [])
            if entities:
                # Display as a tag cloud using st.badge (Streamlit ≥ 1.32)
                # Fall back to a comma-separated list for older versions
                try:
                    cols = st.columns(min(4, len(entities)))
                    for i, entity in enumerate(entities):
                        cols[i % len(cols)].markdown(f"`{entity}`")
                except Exception:
                    st.write(", ".join(entities))
            else:
                st.info("No related entities found.")

        # ── Supply chain relationships (from Neo4j traversal) ──────────────
        st.subheader("🔗 Supply Chain Relationships")
        relationships = result.get("relationships", [])
        if relationships:
            for rel in relationships:
                st.markdown(f"- {rel}")
        else:
            st.info(
                "No graph relationships found. "
                "Ensure Neo4j is running and the graph has been seeded."
            )

        # ── Supporting news snippets ───────────────────────────────────────
        st.subheader("📰 Supporting News")
        news = result.get("supporting_news", [])
        if news:
            for item in news:
                st.markdown(f"- {item}")
        else:
            st.info("No supporting news found.")

        # ── Raw JSON for developers ────────────────────────────────────────
        with st.expander("🛠️ Raw JSON result"):
            st.json(result)

    elif run_button:
        st.warning("Please enter a query before clicking Analyze.")

with ingestion_tab:
    st.subheader("🧾 Text-Based Ingestion")
    st.caption(
        "Use structured JSON directly, or let an agent parse plain text "
        "(news/article style) into the ingestion schema automatically."
    )

    input_mode = st.radio(
        "Input mode",
        options=["Structured JSON", "Agent from article text"],
        horizontal=True,
        key="ingestion_mode",
    )

    if input_mode == "Structured JSON":
        with st.expander("Payload format"):
            labels_text = ", ".join(f"`{label}`" for label in NODE_LABELS)
            rels_text = ", ".join(f"`{rel}`" for rel in RELATIONSHIP_TYPES)
            st.markdown(
                "- Use `event` for one item or `events` for a list of items.\n"
                "- Event objects can include `entities` (list) and optional `entity` (single alias).\n"
                "- Use `graph_edges` for Neo4j relationships.\n"
                f"- Allowed node labels: {labels_text}.\n"
                f"- Allowed relationship types: {rels_text}."
            )

        payload_text = st.text_area(
            "Ingestion JSON",
            value=json.dumps(DEFAULT_INGESTION_PAYLOAD, indent=2),
            height=360,
            key="ingestion_payload",
        )

        ingest_button = st.button(
            "📥 Ingest into Graph + Vector DB",
            type="primary",
            key="ingest_button",
        )

        if ingest_button:
            with st.spinner("Validating payload and writing to databases…"):
                try:
                    ingestion_result = ingest_payload_text(payload_text)
                except Exception as exc:
                    st.error(f"Ingestion error: {exc}")
                else:
                    st.success("Ingestion complete!")
                    metric_1, metric_2, metric_3 = st.columns(3)
                    metric_1.metric("Events Upserted", ingestion_result["ingested_events"])
                    metric_2.metric("Graph Edges Processed", ingestion_result["graph_edges_processed"])
                    metric_3.metric("Constraints Verified", ingestion_result["constraints_verified"])

                    event_ids = ingestion_result.get("event_ids", [])
                    if event_ids:
                        with st.expander("Upserted vector point IDs"):
                            st.code("\n".join(event_ids))

                    with st.expander("🛠️ Raw ingestion result"):
                        st.json(ingestion_result)

    else:
        st.caption(
            "Paste a news article, update, or analyst note. The ingestion "
            "agent will generate events and graph edges using the fixed schema."
        )
        source_text = st.text_area(
            "Article or note text",
            value=DEFAULT_ARTICLE_TEXT,
            height=260,
            key="ingestion_source_text",
        )

        parse_col, ingest_col = st.columns(2)
        parse_button = parse_col.button("🤖 Parse to Payload", key="agent_parse_button")
        ingest_agent_button = ingest_col.button(
            "📥 Parse + Ingest",
            type="primary",
            key="agent_ingest_button",
        )

        if parse_button:
            with st.spinner("Agent is converting text into payload JSON…"):
                try:
                    parsed_payload = parse_plain_text_to_payload(source_text)
                except Exception as exc:
                    st.session_state["agent_parsed_payload"] = None
                    st.error(f"Agent parse error: {exc}")
                else:
                    st.session_state["agent_parsed_payload"] = parsed_payload
                    st.success("Agent parse complete.")

        if ingest_agent_button:
            with st.spinner("Agent parsing and database ingestion in progress…"):
                try:
                    ingestion_result = ingest_plain_text(source_text)
                except Exception as exc:
                    st.error(f"Agent ingestion error: {exc}")
                else:
                    st.session_state["agent_parsed_payload"] = ingestion_result.get("parsed_payload")
                    st.success("Agent parse and ingestion complete!")
                    metric_1, metric_2, metric_3 = st.columns(3)
                    metric_1.metric("Events Upserted", ingestion_result["ingested_events"])
                    metric_2.metric("Graph Edges Processed", ingestion_result["graph_edges_processed"])
                    metric_3.metric("Constraints Verified", ingestion_result["constraints_verified"])

                    event_ids = ingestion_result.get("event_ids", [])
                    if event_ids:
                        with st.expander("Upserted vector point IDs"):
                            st.code("\n".join(event_ids))

                    with st.expander("🛠️ Raw ingestion result"):
                        st.json(ingestion_result)

        latest_payload = st.session_state.get("agent_parsed_payload")
        if latest_payload:
            with st.expander("Agent parsed payload", expanded=True):
                st.json(latest_payload)

# ── .txt File Upload section ───────────────────────────────────────────────────
with ingestion_tab:
    st.divider()
    st.subheader("📄 Upload .txt Document")
    st.caption(
        "Upload a plain-text article or report. The document will be split into "
        "semantic chunks, each processed by the ingestion agent and stored in "
        "Qdrant (per chunk) and Neo4j (deduplicated graph edges)."
    )

    uploaded_file = st.file_uploader("Upload .txt file", type=["txt"], key="txt_file_uploader")

    txt_ingest_button = st.button(
        "📥 Ingest Document",
        type="primary",
        key="txt_ingest_button",
        disabled=uploaded_file is None,
    )

    if txt_ingest_button and uploaded_file is not None:
        text = uploaded_file.read().decode("utf-8")
        with st.spinner("Chunking document and ingesting into Graph + Vector DB…"):
            try:
                doc_result = ingest_document_text(text)
            except Exception as exc:
                st.error(f"Document ingestion error: {exc}")
            else:
                st.success("Document ingestion complete!")
                col_a, col_b, col_c, col_d = st.columns(4)
                col_a.metric("Chunks Processed", doc_result["num_chunks"])
                col_b.metric("Total Events", doc_result["total_events"])
                col_c.metric("Unique Graph Edges", doc_result["total_edges"])
                col_d.metric("Document ID", doc_result["document_id"][:8] + "…")

                with st.expander("🛠️ Raw ingestion result"):
                    st.json(doc_result)
