"""Groq-backed judge helpers for answer-quality evaluation."""

import json
import re
from typing import Any, Tuple

from langchain_core.messages import HumanMessage


def response_text(response: Any) -> str:
    return getattr(response, "content", str(response))


def clarity_score(llm: Any, question: str, reference: str, answer: str) -> Tuple[int, str]:
    prompt = f'''Score the answer for factual completeness and clarity against the reference.
Return only JSON: {{"score": 0-100, "reason": "short reason"}}

Question:
{question}

Reference answer:
{reference}

Candidate answer:
{answer}

Scoring: 0=incorrect or unusable, 50=partly correct but incomplete/unclear, 100=fully correct, complete, and clear.
'''
    response = response_text(llm.invoke([HumanMessage(content=prompt)])).strip()
    match = re.search(r"\{.*\}", response, flags=re.DOTALL)
    if not match:
        raise RuntimeError(f"Judge returned non-JSON output: {response}")
    parsed = json.loads(match.group(0))
    score = int(parsed["score"])
    if not 0 <= score <= 100:
        raise ValueError("Clarity score must be between 0 and 100")
    return score, str(parsed.get("reason", ""))
