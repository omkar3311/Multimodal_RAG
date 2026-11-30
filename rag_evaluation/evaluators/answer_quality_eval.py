"""Measured baseline-vs-RAG answer clarity evaluation using Groq.

The baseline receives no document context. The RAG variant uses the existing
retrieve_chunks and rerank_chunks pipeline, then generate_answer.
"""

import argparse
import csv
import json
import logging
import re
import os
import sys
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_core.messages import HumanMessage
from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from utility import generate_answer, rerank_chunks, retrieve_chunks

QUESTIONS_PATH = PROJECT_ROOT / "rag_evaluation" / "datasets" / "questions.json"
DB_PATH = PROJECT_ROOT / "rag_evaluation" / "eval_db"
COLLECTION_NAME = "attention_paper_eval"
RESULTS_DIR = PROJECT_ROOT / "rag_evaluation" / "results"
EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"


def load_llm() -> ChatGroq:
    load_dotenv(PROJECT_ROOT / ".env")
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        raise RuntimeError("GROQ_API_KEY is missing. Add it to .env or the environment.")
    return ChatGroq(model="openai/gpt-oss-20b", temperature=0, api_key=api_key)


def text(response: Any) -> str:
    return getattr(response, "content", str(response))


def clarity_score(llm: ChatGroq, question: str, reference: str, answer: str) -> tuple[int, str]:
    prompt = f"""Score the answer for factual completeness and clarity against the reference.
Return only JSON: {{"score": 0-100, "reason": "short reason"}}

Question:
{question}

Reference answer:
{reference}

Candidate answer:
{answer}

Scoring: 0=incorrect or unusable, 50=partly correct but incomplete/unclear, 100=fully correct, complete, and clear.
"""
    response = text(llm.invoke([HumanMessage(content=prompt)])).strip()
    match = re.search(r"\{.*\}", response, flags=re.DOTALL)
    if not match:
        raise RuntimeError(f"Judge returned non-JSON output: {response}")
    parsed = json.loads(match.group(0))
    score = int(parsed["score"])
    if score < 0 or score > 100:
        raise ValueError("Clarity score must be between 0 and 100")
    return score, str(parsed.get("reason", ""))


def run(experiment_id: str = "answer_quality") -> tuple[Path, Path]:
    with QUESTIONS_PATH.open("r", encoding="utf-8") as file:
        questions = json.load(file)
    if not questions:
        raise ValueError("questions.json is empty")

    llm = load_llm()
    embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)
    store = Chroma(collection_name=COLLECTION_NAME, embedding_function=embeddings, persist_directory=str(DB_PATH))

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    details_path = RESULTS_DIR / f"answer_quality_details_{experiment_id}.csv"
    summary_path = RESULTS_DIR / f"answer_quality_summary_{experiment_id}.csv"

    baseline_scores = []
    rag_scores = []

    with details_path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=[
            "question_id", "question", "reference_answer", "baseline_answer",
            "baseline_score", "baseline_judge_reason", "rag_answer", "rag_score",
            "rag_judge_reason", "score_improvement", "retrieved_chunk_ids",
        ])
        writer.writeheader()

        for item in questions:
            question_id = item["question_id"]
            question = item["question"]
            reference = item["reference_answer"]

            baseline_answer = text(llm.invoke([
                HumanMessage(content=f"Answer clearly and concisely using only the information you know: {question}")
            ]))

            retrieved = retrieve_chunks(question, store, k=10)
            reranked = rerank_chunks(question, retrieved, top_k=3)
            rag_answer = generate_answer(llm, question, reranked)
            retrieved_ids = [doc.metadata.get("chunk_id", "") for doc in retrieved]

            baseline_score, baseline_reason = clarity_score(llm, question, reference, baseline_answer)
            rag_score, rag_reason = clarity_score(llm, question, reference, rag_answer)
            baseline_scores.append(baseline_score)
            rag_scores.append(rag_score)

            writer.writerow({
                "question_id": question_id,
                "question": question,
                "reference_answer": reference,
                "baseline_answer": baseline_answer,
                "baseline_score": baseline_score,
                "baseline_judge_reason": baseline_reason,
                "rag_answer": rag_answer,
                "rag_score": rag_score,
                "rag_judge_reason": rag_reason,
                "score_improvement": rag_score - baseline_score,
                "retrieved_chunk_ids": " | ".join(retrieved_ids),
            })

    baseline_average = sum(baseline_scores) / len(baseline_scores)
    rag_average = sum(rag_scores) / len(rag_scores)
    absolute_improvement = rag_average - baseline_average
    relative_improvement = (absolute_improvement / baseline_average * 100) if baseline_average else 0.0

    with summary_path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=["metric", "value"])
        writer.writeheader()
        writer.writerows([
            {"metric": "Questions evaluated", "value": len(questions)},
            {"metric": "Baseline average clarity (0-100)", "value": f"{baseline_average:.2f}"},
            {"metric": "RAG average clarity (0-100)", "value": f"{rag_average:.2f}"},
            {"metric": "Absolute clarity improvement (points)", "value": f"{absolute_improvement:.2f}"},
            {"metric": "Relative improvement (%)", "value": f"{relative_improvement:.2f}"},
        ])

    print("Answer-quality evaluation complete")
    print(f"Baseline average: {baseline_average:.2f}/100")
    print(f"RAG average: {rag_average:.2f}/100")
    print(f"Improvement: +{absolute_improvement:.2f} points ({relative_improvement:.2f}% relative)")
    print(f"Details: {details_path}")
    print(f"Summary: {summary_path}")
    return details_path, summary_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare baseline and RAG answer clarity")
    parser.add_argument("--experiment-id", default="answer_quality")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    run(args.experiment_id)


if __name__ == "__main__":
    main()
