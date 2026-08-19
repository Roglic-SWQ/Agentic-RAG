import sys
import unittest
from pathlib import Path


sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from evaluation.hop_aware_eval import aggregate_tool_metrics, compute_tool_call_metrics


class HopAwareToolMetricsTest(unittest.TestCase):
    def test_tool_call_metrics_compare_retrieved_chunks_to_gold_hops(self):
        state = {
            "evidence": [
                {
                    "tool": "semantic_search",
                    "query": "cash flow",
                    "results": [
                        {"chunk_id": "gold_a"},
                        {"chunk_id": "noise"},
                    ],
                }
            ]
        }
        qa_item = {
            "hops": [
                {"doc_chunk_id": "gold_a"},
                {"doc_chunk_id": "gold_b"},
            ]
        }

        metrics = compute_tool_call_metrics(state, qa_item)

        self.assertEqual(metrics["gold_chunks"], 2)
        self.assertEqual(metrics["retrieved_chunks"], 2)
        self.assertEqual(metrics["matched_chunks"], 1)
        self.assertEqual(metrics["tool_calls"], 1)
        self.assertEqual(metrics["hop_recall"], 0.5)
        self.assertEqual(metrics["retrieval_precision"], 0.5)
        self.assertFalse(metrics["covered_all_gold"])

    def test_aggregate_tool_metrics_averages_numeric_metrics(self):
        metrics = [
            {
                "hop_recall": 1.0,
                "retrieval_precision": 0.5,
                "covered_all_gold": True,
                "tool_calls": 2,
                "retrieved_chunks": 4,
                "tool_usage": {"semantic_search": 2},
            },
            {
                "hop_recall": 0.0,
                "retrieval_precision": 0.0,
                "covered_all_gold": False,
                "tool_calls": 1,
                "retrieved_chunks": 0,
                "tool_usage": {"keyword_search": 1},
            },
        ]

        aggregate = aggregate_tool_metrics(metrics)

        self.assertEqual(aggregate["num_samples"], 2)
        self.assertEqual(aggregate["avg_hop_recall"], 0.5)
        self.assertEqual(aggregate["avg_retrieval_precision"], 0.25)
        self.assertEqual(aggregate["covered_all_gold_rate"], 0.5)
        self.assertEqual(aggregate["avg_tool_calls"], 1.5)
        self.assertEqual(aggregate["avg_retrieved_chunks"], 2.0)
        self.assertEqual(
            aggregate["tool_usage"],
            {"semantic_search": 2, "keyword_search": 1},
        )


if __name__ == "__main__":
    unittest.main()
