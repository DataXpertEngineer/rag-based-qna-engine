"""Vectorstore: real FAISS and real embeddings. No LLM."""
import tempfile
from pathlib import Path

import pytest

import embeddings
import vectorstore
from langchain_core.documents import Document


def test_build_faiss_from_documents_and_retrieve(sample_documents):
    """Build a real FAISS index from docs and retrieve by query; no LLM."""
    emb = embeddings.get_embeddings("sentence-transformers/all-MiniLM-L6-v2")
    with tempfile.TemporaryDirectory() as tmp:
        faiss_path = str(Path(tmp) / "faiss_index")
        index = vectorstore.build_faiss_index(sample_documents, emb, faiss_path)
    assert index is not None
    docs = vectorstore.retrieve_top_k(index, "What is the capital of France?", k=2)
    assert len(docs) == 2
    assert any("Paris" in d.page_content for d in docs)


def test_load_existing_faiss_index(sample_documents):
    """If FAISS path already exists, we load from disk instead of rebuilding."""
    emb = embeddings.get_embeddings("sentence-transformers/all-MiniLM-L6-v2")
    with tempfile.TemporaryDirectory() as tmp:
        faiss_path = str(Path(tmp) / "faiss_index")
        vectorstore.build_faiss_index(sample_documents, emb, faiss_path)
        loaded = vectorstore.build_faiss_index([], emb, faiss_path)
    docs = vectorstore.retrieve_top_k(loaded, "Python", k=1)
    assert len(docs) == 1
    assert "Python" in docs[0].page_content
