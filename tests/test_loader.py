"""Loader: real load_and_chunk_pdf. Only test what we can without a real PDF."""
import pytest

import loader


def test_missing_path_raises():
    """Asking for a path that does not exist should raise FileNotFoundError."""
    with pytest.raises(FileNotFoundError) as exc_info:
        loader.load_and_chunk_pdf("/nonexistent/path/for/pdf", chunk_size=100, chunk_overlap=0)
    assert "not found" in str(exc_info.value).lower() or "nonexistent" in str(exc_info.value).lower()


def test_empty_directory_returns_empty_chunks(tmp_path):
    """A directory that exists but has no PDFs should yield no chunks."""
    chunks = loader.load_and_chunk_pdf(str(tmp_path), chunk_size=100, chunk_overlap=0)
    assert chunks == []
