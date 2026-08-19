import importlib
import os
import sys
import unittest
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))


class RunEvalConfigTest(unittest.TestCase):
    def test_registers_served_vllm_model_override(self):
        os.environ["VLLM_BASE_URL"] = "http://localhost:19097/v1"
        import llm.client as llm_client
        import evaluation.run_eval as run_eval

        llm_client = importlib.reload(llm_client)
        run_eval = importlib.reload(run_eval)
        llm_client.MODEL_CONFIGS.pop("Qwen3-4B-SFT-ZH", None)

        run_eval._ensure_local_model_config(llm_client, "Qwen3-4B-SFT-ZH")

        config = llm_client.MODEL_CONFIGS["Qwen3-4B-SFT-ZH"]
        self.assertEqual(config.url, "http://localhost:19097/v1")
        self.assertEqual(config.model_name, "Qwen3-4B-SFT-ZH")
        self.assertEqual(config.api_key, "EMPTY")


if __name__ == "__main__":
    unittest.main()
