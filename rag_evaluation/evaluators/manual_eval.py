"""Run isolated, similarity-only RAG retrieval evaluation.

This script never reranks documents, calls an LLM, or invokes a production endpoint.
"""

import argparse
import csv
import json
import logging
import re
import sys
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings

from rag_evaluation.metrics.retrieval_metrics import (
    f1_score_at_k,
    hit_rate_at_k,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
    reciprocal_rank,
)

EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"
QUESTIONS_PATH = PROJECT_ROOT / "rag_evaluation" / "datasets" / "questions.json"
DB_PATH = PROJECT_ROOT / "rag_evaluation" / "eval_db"
COLLECTION_NAME = "attention_paper_eval"
CATALOGUE_PATH = PROJECT_ROOT / "rag_evaluation" / "results" / "chunk_catalog.csv"
RESULTS_DIR = PROJECT_ROOT / "rag_evaluation" / "results"


def load_questions(path: Path) -> List[dict]:
    if not path.is_file():
        raise FileNotFoundError(f"Evaluation question file not found: {path}")
    try:
        with path.open("r", encoding="utf-8"):
            questions = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid JSON in {path}: {exc}") from exc
    if not isinstance(questions, list):
        raise ValueError("questions.json must contain a JSON array")

    required = {"question_id", "question", "reference_answer", "relevant_chunk_ids"}
    for index, item in enumerate(questions):
        if not isinstance(item, dict):
            raise ValueError(f"Question at index {index} must be a JSON object")
        missing = required - item.keys()
        if missing:
            raise ValueError(f"Question at index {index} is missing fields: {sorted(missing)}")
        if not isinstance(item["relevant_chunk_ids"], list):
            raise ValueError(f"relevant_chunk_ids for {item['question_id']} must be an array")
    return questions


def load_catalogue(path: Path) -> Dict[str, str]:
    if not path.is_file():
        raise FileNotFoundError(
            f"Chunk catalogue not found: {path}. Run rag_evaluation/build_dataset.py first."
        )
    catalogue: Dict[str, str] = {}
    with path.open("r", encoding="utf-8", newline="") as csv_file:
        reader = csv.DictReader(csv_file)
        if reader.fieldnames is None or not {"chunk_id", "content"}.issubset(reader.fieldnames):
            raise ValueError("chunk_catalog.csv must contain chunk_id and content columns")
        for row in reader:
            chunk_id = str(row["chunk_id"])
            if chunk_id:
                catalogue[chunk_id] = row["content"]
    if not catalogue:
        raise ValueError("chunk_catalog.csv contains no chunks")
    return catalogue


def unique_ids(ids: Iterable[str]) -> List[str]:
    seen = set()
    output = []
    for item in ids:
        if item not in seen:
            seen.add(item)
            output.append(item)
    return output


def experiment_suffix(experiment_id: Optional[str]) -> str:
    if not experiment_id:
        return ""
    safe = re.sub(r"[^A-Za-z0-9_.-]+", "_", experiment_id).strip("_.-")
    if not safe:
        raise ValueError("experiment_id contains no usable characters")
    return f"_{safe}"


def run_evaluation(k: int = 5, experiment_id: Optional[str] = None) -> tuple[Path, Path]:
    if isinstance(k, bool) or not isinstance(k, int) or k <= 0:
        raise ValueError("K must be a positive integer")

    questions = load_questions(QUESTIONS_PATH)
    if not questions:
        raise ValueError("The evaluation dataset is empty")
    catalogue = load_catalogue(CATALOGUE_PATH)

    embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)
    store = Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=embeddings,
        persist_directory=str(DB_PATH),
    )
    try:
        collection_count = store._collection.count()
    except Exception as exc:
        raise RuntimeError(f"Could not inspect Chroma evaluation collection '{COLLECTION_NAME}'") from exc
    if collection_count == 0:
        raise RuntimeError(
            f"Evaluation collection '{COLLECTION_NAME}' is empty or missing. "
            "Run: python rag_evaluation/build_dataset.py"
        )

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    suffix = experiment_suffix(experiment_id)
    retrieval_path = RESULTS_DIR / f"retrieval_evaluation_k{k}{suffix}.csv"
    summary_path = RESULTS_DIR / f"retrieval_summary_k{k}{suffix}.csv"

    evaluated = 0
    skipped = 0
    metric_totals = {
        "precision": 0.0,
        "recall": 0.0,
        "f1": 0.0,
        "hit_rate": 0.0,
        "mrr": 0.0,
        "ndcg": 0.0,
    }
    retrieval_distances: List[float] = []

    fieldnames = [
        "question_id", "query", "reference_answer", "relevant_chunk_ids",
        "relevant_documents", "retrieved_chunk_ids", "retrieved_documents",
        "similarity_distances", f"precision@{k}", f"recall@{k}", f"f1@{k}",
        f"hit_rate@{k}", f"reciprocal_rank@{k}", f"ndcg@{k}",
    ]

    with retrieval_path.open("w", encoding="utf-8", newline="") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
        writer.writeheader()

        for item in questions:
            question_id = str(item["question_id"])
            query = str(item["question"])
            reference_answer = str(item["reference_answer"])
            relevant_ids = unique_ids(str(chunk_id) for chunk_id in item["relevant_chunk_ids"])

            if not relevant_ids:
                skipped += 1
                logging.info("Skipping %s: no manually labelled relevant chunk IDs", question_id)
                continue

            missing_ids = [chunk_id for chunk_id in relevant_ids if chunk_id not in catalogue]
            if missing_ids:
                raise RuntimeError(
                    f"Question {question_id} contains unknown relevant chunk IDs: {missing_ids}. "
                    "Check rag_evaluation/results/chunk_catalog.csv."
                )

            retrieved_pairs = store.similarity_search_with_score(query=query, k=k)
            retrieved_ids: List[str] = []
            retrieved_documents: List[str] = []
            distances: List[float] = []

            for document, distance in retrieved_pairs:
                chunk_id = str(document.metadata.get("chunk_id", ""))
                if not chunk_id:
                    raise RuntimeError(
                        f"Retrieved document for {question_id} is missing chunk_id metadata"
                    )
                if chunk_id not in retrieved_ids:
                    retrieved_ids.append(chunk_id)
                    retrieved_documents.append(document.page_content)
                distances.append(float(distance))

            retrieved_distances = [float(distance) for distance in distances]
            retrieval_distances.extend(retrieved_distances)

            precision = precision_at_k(relevant_ids, retrieved_ids, k)
            recall = recall_at_k(relevant_ids, retrieved_ids, k)
            f1 = f1_score_at_k(relevant_ids, retrieved_ids, k)
            hit_rate = hit_rate_at_k(relevant_ids, retrieved_ids, k)
            reciprocal = reciprocal_rank(relevant_ids, retrieved_ids, k)
            ndcg = ndcg_at_k(relevant_ids, retrieved_ids, k)

            evaluated += 1
            metric_totals["precision"] += precision
            metric_totals["recall"] += recall
            metric_totals["f1"] += f1
            metric_totals["hit_rate"] += hit_rate
            metric_totals["mrr"] += reciprocal
            metric_totals["ndcg"] += ndcg

            writer.writerow({
                "question_id": question_id,
                "query": query,
                "reference_answer": reference_answer,
                "relevant_chunk_ids": " | ".join(relevant_ids),
                "relevant_documents": " | ".join(catalogue[chunk_id] for chunk_id in relevant_ids),
                "retrieved_chunk_ids": " | ".join(retrieved_ids),
                "retrieved_documents": " | ".join(retrieved_documents),
                "similarity_distances": " | ".join(f"{distance:.8f}" for distance in retrieved_distances),
                f"precision@{k}": f"{precision:.8f}",
                f"recall@{k}": f"{recall:.8f}",
                f"f1@{k}": f"{f1:.8f}",
                f"hit_rate@{k}": f"{hit_rate:.8f}",
                f"reciprocal_rank@{k}": f"{reciprocal:.8f}",
                f"ndcg@{k}": f"{ndcg:.8f}",
            })

    if evaluated == 0:
        average = lambda value: 0.0
    else:
        average = lambda value: value / evaluated

    average_distance = (
        sum(retrieval_distances) / len(retrieval_distances)
        if retrieval_distances
        else 0.0
    )

    summary_rows = [
        {"metric": "Number of evaluated questions", "value": evaluated},
        {"metric": "Number of skipped questions", "value": skipped},
        {"metric": f"Precision@{k} average", "value": f"{average(metric_totals['precision']):.8f}"},
        {"metric": f"Recall@{k} average", "value": f"{average(metric_totals['recall']):.8f}"},
        {"metric": f"F1@{k} average", "value": f"{average(metric_totals['f1']):.8f}"},
        {"metric": f"Hit Rate@{k} average", "value": f"{average(metric_totals['hit_rate']):.8f}"},
        {"metric": f"MRR@{k}", "value": f"{average(metric_totals['mrr']):.8f}"},
        {"metric": f"NDCG@{k} average", "value": f"{average(metric_totals['ndcg']):.8f}"},
        {"metric": "Average retrieval distance", "value": f"{average_distance:.8f}"},
    ]

    with summary_path.open("w", encoding="utf-8", newline="") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=["metric", "value"])
        writer.writeheader()
        writer.writerows(summary_rows)

    print("\nSimilarity retrieval evaluation report")
    print("=" * 42)
    print(f"K: {k}")
    print(f"Collection: {COLLECTION_NAME}")
    print(f"Evaluated questions: {evaluated}")
    print(f"Skipped questions: {skipped}")
    if evaluated:
        print(f"Precision@{k}: {average(metric_totals['precision']):.4f}")
        print(f"Recall@{k}: {average(metric_totals['recall']):.4f}")
        print(f"F1@{k}: {average(metric_totals['f1']):.4f}")
        print(f"Hit Rate@{k}: {average(metric_totals['hit_rate']):.4f}")
        print(f"MRR@{k}: {average(metric_totals['mrr']):.4f}")
        print(f"NDCG@{k}: {average(metric_totals['ndcg']):.4f}")
    print(f"Average retrieval distance: {average_distance:.8f}")
    print(f"Question results: {retrieval_path}")
    print(f"Summary: {summary_path}")

    return retrieval_path, summary_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate initial ChromaDB similarity retrieval")
    parser.add_argument("--k", type=int, default=5, choices=[3, 5, 10], help="Retrieval depth")
    parser.add_argument("--experiment-id", default=None, help="Optional identifier appended to output filenames")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    try:
        run_evaluation(k=args.k, experiment_id=args.experiment_id)
    except Exception as exc:
        logging.error("Retrieval evaluation failed: %s", exc)
        raise


if __name__ == "__main__":
    main()
