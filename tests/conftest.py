"""Pytest config and shared fixtures. Tests run from project root with src on path."""
import sys
from pathlib import Path

import pytest
from langchain_core.documents import Document

# Ensure src is importable when running pytest from project root
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))


@pytest.fixture
def sample_documents():
    """A few text chunks for building a real FAISS index (no LLM)."""
    return [
        Document(page_content="The capital of France is Paris. It is a major European city.", metadata={"source": "doc1"}),
        Document(page_content="Python is a programming language. It is used for scripting and apps.", metadata={"source": "doc2"}),
        Document(page_content="RAG stands for retrieval-augmented generation. It combines search with LLMs.", metadata={"source": "doc3"}),
    ]
