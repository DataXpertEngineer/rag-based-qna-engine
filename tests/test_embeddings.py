"""Embeddings: real get_embeddings and embed methods. No mocks."""
import pytest

import embeddings


def test_get_embeddings_returns_embedder():
    """get_embeddings returns an object that can embed query and documents."""
    emb = embeddings.get_embeddings("sentence-transformers/all-MiniLM-L6-v2")
    assert emb is not None
    assert hasattr(emb, "embed_query")
    assert hasattr(emb, "embed_documents")


def test_embed_query_returns_list_of_floats():
    """A single query string becomes a list of floats (vector)."""
    emb = embeddings.get_embeddings("sentence-transformers/all-MiniLM-L6-v2")
    vec = emb.embed_query("What is the capital of France?")
    assert isinstance(vec, list)
    assert len(vec) > 0
    assert all(isinstance(x, float) for x in vec)


def test_embed_documents_returns_list_of_vectors():
    """A list of texts becomes a list of float vectors."""
    emb = embeddings.get_embeddings("sentence-transformers/all-MiniLM-L6-v2")
    vecs = emb.embed_documents(["First sentence.", "Second sentence."])
    assert isinstance(vecs, list)
    assert len(vecs) == 2
    assert all(isinstance(v, list) and all(isinstance(x, float) for x in v) for v in vecs)
