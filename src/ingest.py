"""
ingest.py
---------
Loads company documents (PDF, DOCX, TXT, MD) from a folder, splits them into
overlapping chunks, embeds them with a local Ollama embedding model, and
persists them into a Chroma vector store on disk.

Usage:
    python src/ingest.py --data-dir data --persist-dir vector_store
"""

import argparse
import os
import sys

from langchain_community.document_loaders import (
    PyPDFLoader,
    Docx2txtLoader,
    TextLoader,
)
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_ollama import OllamaEmbeddings
from langchain_chroma import Chroma

# Map file extensions to the loader class that knows how to read them
LOADER_MAP = {
    ".pdf": PyPDFLoader,
    ".docx": Docx2txtLoader,
    ".txt": TextLoader,
    ".md": TextLoader,
}


def load_documents(data_dir: str):
    """Walk data_dir and load every supported file into LangChain Document objects."""
    documents = []
    skipped = []

    for root, _, files in os.walk(data_dir):
        for filename in files:
            ext = os.path.splitext(filename)[1].lower()
            loader_cls = LOADER_MAP.get(ext)
            filepath = os.path.join(root, filename)

            if loader_cls is None:
                skipped.append(filename)
                continue

            try:
                loader = loader_cls(filepath)
                docs = loader.load()
                # Attach clean source metadata (just the filename, not full path)
                for doc in docs:
                    doc.metadata["source"] = filename
                documents.extend(docs)
                print(f"  loaded: {filename} ({len(docs)} page(s)/section(s))")
            except Exception as e:
                print(f"  FAILED to load {filename}: {e}")

    if skipped:
        print(f"\nSkipped unsupported files: {skipped}")

    return documents


def chunk_documents(documents, chunk_size=800, chunk_overlap=120):
    """Split long documents into smaller overlapping chunks for better retrieval."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks = splitter.split_documents(documents)
    return chunks


def build_vector_store(chunks, persist_dir: str, embedding_model: str):
    """Embed chunks and persist them to a local Chroma vector store."""
    embeddings = OllamaEmbeddings(model=embedding_model)

    vector_store = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=persist_dir,
        collection_name="company_knowledge_base",
    )
    return vector_store


def main():
    parser = argparse.ArgumentParser(description="Ingest company documents into the knowledge base.")
    parser.add_argument("--data-dir", default="data", help="Folder containing source documents")
    parser.add_argument("--persist-dir", default="vector_store", help="Where to store the vector DB")
    parser.add_argument("--embedding-model", default="nomic-embed-text",
                         help="Ollama embedding model to use (must be pulled first)")
    args = parser.parse_args()

    if not os.path.isdir(args.data_dir):
        print(f"Error: data directory '{args.data_dir}' does not exist.")
        sys.exit(1)

    print(f"Loading documents from '{args.data_dir}'...")
    documents = load_documents(args.data_dir)

    if not documents:
        print("No documents were loaded. Add .pdf, .docx, .txt, or .md files to the data folder.")
        sys.exit(1)

    print(f"\nLoaded {len(documents)} document section(s). Splitting into chunks...")
    chunks = chunk_documents(documents)
    print(f"Created {len(chunks)} chunks.")

    print(f"\nEmbedding chunks with '{args.embedding_model}' and saving to '{args.persist_dir}'...")
    build_vector_store(chunks, args.persist_dir, args.embedding_model)

    print("\nDone. The knowledge base is ready. Run queries with: python src/main.py ask \"your question\"")


if __name__ == "__main__":
    main()
