"""
Tests for ingest.py - document loading and chunking.

These tests only exercise load_documents() and chunk_documents(), which work
on local files and don't need Ollama running. build_vector_store() is not
tested here since it requires a live Ollama server for embeddings - that's
covered by manual/integration testing per the README.
"""

import sys
import os
import tempfile

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from ingest import load_documents, chunk_documents


def test_load_documents_reads_txt_files():
    with tempfile.TemporaryDirectory() as tmpdir:
        with open(os.path.join(tmpdir, "policy.txt"), "w") as f:
            f.write("This is a company policy about remote work.")

        docs = load_documents(tmpdir)
        assert len(docs) == 1
        assert "remote work" in docs[0].page_content


def test_load_documents_sets_source_metadata():
    with tempfile.TemporaryDirectory() as tmpdir:
        with open(os.path.join(tmpdir, "handbook.txt"), "w") as f:
            f.write("Employee handbook content.")

        docs = load_documents(tmpdir)
        assert docs[0].metadata["source"] == "handbook.txt"


def test_load_documents_skips_unsupported_file_types():
    with tempfile.TemporaryDirectory() as tmpdir:
        with open(os.path.join(tmpdir, "notes.txt"), "w") as f:
            f.write("Valid text file.")
        with open(os.path.join(tmpdir, "image.png"), "wb") as f:
            f.write(b"\x89PNG\r\n\x1a\n")  # fake binary, not a real image

        docs = load_documents(tmpdir)
        # Only the .txt file should have been loaded
        assert len(docs) == 1
        assert docs[0].metadata["source"] == "notes.txt"


def test_load_documents_empty_dir_returns_empty_list():
    with tempfile.TemporaryDirectory() as tmpdir:
        docs = load_documents(tmpdir)
        assert docs == []


def test_chunk_documents_splits_long_text():
    from langchain_core.documents import Document

    long_text = "Sentence about company policy. " * 200  # long enough to force multiple chunks
    docs = [Document(page_content=long_text, metadata={"source": "long.txt"})]

    chunks = chunk_documents(docs, chunk_size=200, chunk_overlap=20)
    assert len(chunks) > 1
    # Metadata should be preserved across all chunks
    assert all(chunk.metadata["source"] == "long.txt" for chunk in chunks)


def test_chunk_documents_short_text_stays_single_chunk():
    from langchain_core.documents import Document

    short_text = "A short company policy statement."
    docs = [Document(page_content=short_text, metadata={"source": "short.txt"})]

    chunks = chunk_documents(docs, chunk_size=800, chunk_overlap=120)
    assert len(chunks) == 1
    assert chunks[0].page_content == short_text
