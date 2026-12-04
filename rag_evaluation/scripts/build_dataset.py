"""Build the isolated ChromaDB evaluation database and chunk catalogue.

This script is intentionally separate from manual_eval.py. Run it only when the
PDF, chunking configuration, or evaluation collection needs to be rebuilt.
"""

import argparse
import csv
import logging
import os
import sys
from pathlib import Path
from typing import Optional

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings

from utility import clear_vector_store, create_vector_store, load_document_by_type

EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200
DEFAULT_DB_PATH = PROJECT_ROOT / "rag_evaluation" / "eval_db"
DEFAULT_COLLECTION_NAME = "attention_paper_eval"


def resolve_pdf(explicit_pdf: Optional[str]) -> Path:
    candidates = []
    if explicit_pdf:
        candidates.append(Path(explicit_pdf).expanduser())
    candidates.extend([
        PROJECT_ROOT / "uploads" / "attention_is_all_you_need.pdf",
        PROJECT_ROOT / "uploads" / "attention_all_you_need.pdf",
        PROJECT_ROOT / "uploads" / "chat_1793085387847" / "attention_all_you_need.pdf",
    ])
    for candidate in candidates:
        if candidate.is_file():
            return candidate.resolve()
    raise FileNotFoundError(
        "Could not find the Attention Is All You Need PDF. Checked: "
        + ", ".join(str(candidate) for candidate in candidates)
    )


def build_dataset(pdf_path: Optional[str] = None, db_path: Optional[str] = None, collection_name: str = DEFAULT_COLLECTION_NAME) -> Path:
    pdf = resolve_pdf(pdf_path)
    database = Path(db_path).expanduser().resolve() if db_path else DEFAULT_DB_PATH
    results_dir = PROJECT_ROOT / "rag_evaluation" / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    catalogue_path = results_dir / "chunk_catalog.csv"

    embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)
    store = Chroma(
        collection_name=collection_name,
        embedding_function=embeddings,
        persist_directory=str(database),
    )

    # This collection is dedicated to evaluation. It never touches production ChromaDB.
    clear_vector_store(store)
    store = create_vector_store(
        file_paths=[str(pdf)],
        embedding_model=embeddings,
        persist_directory=str(database),
        vector_store=store,
        collection_name=collection_name,
    )

    raw = store.get(include=["documents", "metadatas"])
    ids = raw.get("ids") or []
    documents = raw.get("documents") or []
    metadatas = raw.get("metadatas") or []

    missing_ids = [i for i, chunk_id in enumerate(ids) if not chunk_id]
    if missing_ids:
        raise RuntimeError("One or more indexed chunks has no stable chunk ID")

    with catalogue_path.open("w", encoding="utf-8", newline="") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=["chunk_id", "page", "filename", "content"])
        writer.writeheader()
        for chunk_id, content, metadata in zip(ids, documents, metadatas):
            metadata = metadata or {}
            raw_page = metadata.get("page", metadata.get("page_number", ""))
            try:
                page = int(raw_page) + 1 if str(raw_page).strip() else ""
            except (TypeError, ValueError):
                page = raw_page
            writer.writerow({
                "chunk_id": chunk_id,
                "page": page,
                "filename": metadata.get("filename", pdf.name),
                "content": content,
            })

    print(f"Built evaluation collection '{collection_name}' in {database}")
    print(f"Indexed {len(ids)} chunks from {pdf.name}")
    print(f"Chunk catalogue: {catalogue_path}")
    return catalogue_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Build the isolated RAG retrieval evaluation dataset")
    parser.add_argument("--pdf", default=None, help="PDF path (default: look for attention_is_all_you_need.pdf, then available variants)")
    parser.add_argument("--db", default=None, help="Evaluation database directory")
    parser.add_argument("--collection", default=DEFAULT_COLLECTION_NAME, help="Evaluation Chroma collection name")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    try:
        build_dataset(args.pdf, args.db, args.collection)
    except Exception as exc:
        logging.error("Evaluation database build failed: %s", exc)
        raise


if __name__ == "__main__":
    main()
