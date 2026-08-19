import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))


class RunJudgeBatchTest(unittest.TestCase):
    def test_judges_run_eval_result_file_and_writes_summary_metrics(self):
        from scripts.run_judge_batch import judge_files

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            result_path = tmp_path / "eval_all_2_Qwen3-4B-SFT-ZH-final_financial.json"
            data_dir = tmp_path / "data"
            data_dir.mkdir()

            result_path.write_text(
                json.dumps(
                    {
                        "summary": {"num_samples": 2, "avg_em": 0.0, "avg_f1": 0.25},
                        "results": [
                            {
                                "idx": 0,
                                "question": "Question one?",
                                "gold": "Gold one",
                                "prediction": "Prediction one",
                                "evidence_text": "[c1] report\nEvidence one",
                            },
                            {
                                "idx": 1,
                                "question": "Question two?",
                                "gold": "Gold two",
                                "prediction": "Prediction two",
                                "evidence_text": "[c2] report\nEvidence two",
                            },
                        ],
                    }
                ),
                encoding="utf-8",
            )
            (data_dir / "qa_pairs.json").write_text(
                json.dumps(
                    [
                        {
                            "final_question": "Question one?",
                            "hops": [{"hop_idx": 1, "doc_chunk_id": "c1"}],
                        },
                        {
                            "final_question": "Question two?",
                            "hops": [{"hop_idx": 1, "doc_chunk_id": "c2"}],
                        },
                    ]
                ),
                encoding="utf-8",
            )
            (data_dir / "corpus.json").write_text(
                json.dumps(
                    [
                        {"chunk_id": "c1", "title": "Doc 1", "text": "Gold doc one"},
                        {"chunk_id": "c2", "title": "Doc 2", "text": "Gold doc two"},
                    ]
                ),
                encoding="utf-8",
            )

            with patch("evaluation.llm_judge.judge_answer_correctness", side_effect=[1.0, 0.5]), \
                patch("evaluation.llm_judge.judge_faithfulness", side_effect=[0.8, 0.6]), \
                patch("evaluation.llm_judge.judge_context_precision", side_effect=[0.9, 0.7]):
                out_paths = judge_files([str(result_path)], workers=1, lang="zh", data_dir=str(data_dir))

            self.assertEqual(out_paths, [str(tmp_path / "eval_all_2_Qwen3-4B-SFT-ZH-final_financial_judged.json")])
            judged = json.loads(Path(out_paths[0]).read_text(encoding="utf-8"))

            self.assertEqual(judged["summary"]["avg_judge_correctness"], 0.75)
            self.assertEqual(judged["summary"]["avg_judge_faithfulness"], 0.7)
            self.assertEqual(judged["summary"]["avg_judge_ctx_precision"], 0.8)
            self.assertEqual(judged["results"][0]["judge_correctness"], 1.0)
            self.assertEqual(judged["results"][1]["judge_ctx_precision"], 0.7)


if __name__ == "__main__":
    unittest.main()
