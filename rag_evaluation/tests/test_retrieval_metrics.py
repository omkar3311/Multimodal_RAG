"""Unit tests for binary retrieval metrics."""

import unittest

try:
    from rag_evaluation.metrics.retrieval_metrics import (
        dcg_at_k,
        f1_score_at_k,
        hit_rate_at_k,
        ndcg_at_k,
        precision_at_k,
        recall_at_k,
        reciprocal_rank,
    )
except ImportError:
    from retrieval_metrics import (
        dcg_at_k,
        f1_score_at_k,
        hit_rate_at_k,
        ndcg_at_k,
        precision_at_k,
        recall_at_k,
        reciprocal_rank,
    )


class RetrievalMetricsTests(unittest.TestCase):
    def test_precision_recall_f1_and_hit(self):
        relevant = ["a", "b"]
        retrieved = ["a", "x", "b", "y"]
        self.assertAlmostEqual(precision_at_k(relevant, retrieved, 3), 2 / 3)
        self.assertAlmostEqual(recall_at_k(relevant, retrieved, 3), 1.0)
        self.assertAlmostEqual(f1_score_at_k(relevant, retrieved, 3), 0.8)
        self.assertEqual(hit_rate_at_k(relevant, retrieved, 3), 1.0)

    def test_reciprocal_rank_and_duplicate_ids(self):
        self.assertEqual(reciprocal_rank(["b"], ["x", "b", "b"], 3), 1 / 2)

    def test_dcg_ndcg_and_empty_labels(self):
        relevant = ["a", "b"]
        retrieved = ["x", "a", "b"]
        self.assertGreater(dcg_at_k(relevant, retrieved, 3), 0.0)
        self.assertGreater(ndcg_at_k(relevant, retrieved, 3), 0.0)
        self.assertEqual(ndcg_at_k([], retrieved, 3), 0.0)

    def test_empty_and_validation(self):
        self.assertEqual(precision_at_k(["a"], [], 5), 0.0)
        self.assertEqual(recall_at_k([], ["a"], 5), 0.0)
        self.assertEqual(reciprocal_rank(["a"], [], 5), 0.0)
        with self.assertRaises(ValueError):
            precision_at_k(["a"], ["a"], 0)


if __name__ == "__main__":
    unittest.main()
