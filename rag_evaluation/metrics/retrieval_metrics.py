"""Binary relevance metrics for isolated RAG retrieval evaluation."""

from math import log2
from typing import Dict, Iterable, List, Sequence


def _validate_k(k: int) -> None:
    if isinstance(k, bool) or not isinstance(k, int) or k <= 0:
        raise ValueError("k must be a positive integer")


def _unique(ids: Iterable[str]) -> List[str]:
    """Preserve first-seen order while removing duplicate IDs."""
    result: List[str] = []
    seen = set()
    for item in ids:
        if item not in seen:
            seen.add(item)
            result.append(item)
    return result


def precision_at_k(relevant_ids: Sequence[str], retrieved_ids: Sequence[str], k: int) -> float:
    _validate_k(k)
    retrieved = _unique(retrieved_ids)[:k]
    relevant = set(relevant_ids)
    if not retrieved:
        return 0.0
    hits = sum(document_id in relevant for document_id in retrieved)
    return float(hits) / k


def recall_at_k(relevant_ids: Sequence[str], retrieved_ids: Sequence[str], k: int) -> float:
    _validate_k(k)
    relevant = _unique(relevant_ids)
    if not relevant:
        return 0.0
    retrieved = set(_unique(retrieved_ids)[:k])
    hits = sum(document_id in retrieved for document_id in relevant)
    return float(hits) / len(relevant)


def f1_score_at_k(relevant_ids: Sequence[str], retrieved_ids: Sequence[str], k: int) -> float:
    precision = precision_at_k(relevant_ids, retrieved_ids, k)
    recall = recall_at_k(relevant_ids, retrieved_ids, k)
    if precision + recall == 0:
        return 0.0
    return 2.0 * precision * recall / (precision + recall)


def hit_rate_at_k(relevant_ids: Sequence[str], retrieved_ids: Sequence[str], k: int) -> float:
    _validate_k(k)
    relevant = set(relevant_ids)
    if not relevant:
        return 0.0
    return float(any(document_id in relevant for document_id in _unique(retrieved_ids)[:k]))


def reciprocal_rank(relevant_ids: Sequence[str], retrieved_ids: Sequence[str], k: int | None = None) -> float:
    if k is not None:
        _validate_k(k)
    relevant = set(relevant_ids)
    if not relevant:
        return 0.0
    limit = k if k is not None else len(retrieved_ids)
    seen = set()
    for rank, document_id in enumerate(_unique(retrieved_ids)[:limit], start=1):
        if document_id in seen:
            continue
        seen.add(document_id)
        if document_id in relevant:
            return 1.0 / rank
    return 0.0


def dcg_at_k(relevant_ids: Sequence[str], retrieved_ids: Sequence[str], k: int) -> float:
    _validate_k(k)
    relevant = set(relevant_ids)
    dcg = 0.0
    for rank, document_id in enumerate(_unique(retrieved_ids)[:k], start=1):
        gain = 1.0 if document_id in relevant else 0.0
        dcg += gain / log2(rank + 1)
    return dcg


def ndcg_at_k(relevant_ids: Sequence[str], retrieved_ids: Sequence[str], k: int) -> float:
    _validate_k(k)
    relevant = _unique(relevant_ids)
    if not relevant:
        return 0.0
    actual_dcg = dcg_at_k(relevant, retrieved_ids, k)
    ideal_retrieval = relevant[:k]
    ideal_dcg = sum(1.0 / log2(rank + 1) for rank in range(1, min(len(ideal_retrieval), k) + 1))
    if ideal_dcg == 0:
        return 0.0
    return actual_dcg / ideal_dcg


def evaluate_retrieval(relevant_ids: Sequence[str], retrieved_ids: Sequence[str], k: int = 5) -> Dict[str, float]:
    """Compatibility helper returning one question's metric values."""
    _validate_k(k)
    return {
        f"precision@{k}": precision_at_k(relevant_ids, retrieved_ids, k),
        f"recall@{k}": recall_at_k(relevant_ids, retrieved_ids, k),
        f"f1@{k}": f1_score_at_k(relevant_ids, retrieved_ids, k),
        f"hit_rate@{k}": hit_rate_at_k(relevant_ids, retrieved_ids, k),
        f"reciprocal_rank@{k}": reciprocal_rank(relevant_ids, retrieved_ids, k),
        f"ndcg@{k}": ndcg_at_k(relevant_ids, retrieved_ids, k),
    }
