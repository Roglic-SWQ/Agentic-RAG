import importlib
import os
import sys
import unittest
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))


class EvalAgenticConfigTest(unittest.TestCase):
    def test_retrieval_model_paths_follow_environment(self):
        os.environ["BGE_M3_PATH"] = "/tmp/test-bge-m3"
        os.environ["BGE_RERANKER_PATH"] = "/tmp/test-reranker"

        import scripts.eval_agentic as eval_agentic

        eval_agentic = importlib.reload(eval_agentic)

        self.assertEqual(
            eval_agentic._get_retrieval_model_paths(),
            ("/tmp/test-bge-m3", "/tmp/test-reranker"),
        )

    def test_eval_paths_follow_financial_environment(self):
        os.environ["NEWS_CORPUS_DIR"] = "data/financial_eval"
        os.environ["NEWS_INDEX_DIR"] = "data/financial_all/indexes"

        import config
        import scripts.eval_agentic as eval_agentic

        importlib.reload(config)
        eval_agentic = importlib.reload(eval_agentic)

        self.assertEqual(
            eval_agentic._get_default_eval_paths(),
            ("data/financial_eval", "data/financial_all/indexes"),
        )


if __name__ == "__main__":
    unittest.main()
