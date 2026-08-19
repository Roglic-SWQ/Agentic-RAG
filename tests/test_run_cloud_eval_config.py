import sys
import unittest
from pathlib import Path


sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.run_cloud_eval import _limit_qa_pairs


class RunCloudEvalConfigTest(unittest.TestCase):
    def test_max_samples_limits_qa_pairs(self):
        qa_pairs = [{"id": i} for i in range(5)]

        limited = _limit_qa_pairs(qa_pairs, 2)

        self.assertEqual(limited, [{"id": 0}, {"id": 1}])

    def test_no_max_samples_keeps_all_qa_pairs(self):
        qa_pairs = [{"id": i} for i in range(3)]

        limited = _limit_qa_pairs(qa_pairs, None)

        self.assertEqual(limited, qa_pairs)


if __name__ == "__main__":
    unittest.main()
