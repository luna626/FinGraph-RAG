"""
embeddings.py — Lightweight wrapper around SentenceTransformers.

Keeps all embedding logic in one place so the rest of the pipeline just calls
`get_embedding(text)` without worrying about model loading or batching.
"""

from sentence_transformers import SentenceTransformer
from config import EMBEDDING_MODEL

# Load the model once at import time so repeated calls are fast.
# all-MiniLM-L6-v2 is only ~90 MB and runs well on CPU.
_model = SentenceTransformer(EMBEDDING_MODEL)


def get_embedding(text: str) -> list[float]:
    """
    Embed a single piece of text and return it as a plain Python list.

    SentenceTransformers returns a numpy array; we convert to list so it is
    JSON-serialisable and compatible with Qdrant's Python client.
    """
    vector = _model.encode(text, normalize_embeddings=True)
    return vector.tolist()


def get_embeddings_batch(texts: list[str]) -> list[list[float]]:
    """
    Embed multiple texts in a single forward pass (more efficient than looping).

    Returns a list of embedding vectors in the same order as the input texts.
    """
    vectors = _model.encode(texts, normalize_embeddings=True, batch_size=32)
    return [v.tolist() for v in vectors]
