"""Reserved adapter for exporting the evaluation dataset to framework formats.

This project currently uses local manual retrieval metrics and a local Groq judge.
No RAGAS or DeepEval API calls are made by the core retrieval evaluation.
"""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
QUESTIONS_PATH = PROJECT_ROOT / "rag_evaluation" / "datasets" / "questions.json"


def dataset_path() -> Path:
    return QUESTIONS_PATH
