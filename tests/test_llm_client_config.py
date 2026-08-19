import importlib
import os
import sys
import unittest
from pathlib import Path


sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def _reload_client():
    os.environ["DEEPSEEK_API_KEY"] = "test-deepseek-key"
    import llm.client as client

    return importlib.reload(client)


class LLMClientConfigTest(unittest.TestCase):
    def test_deepseek_judge_is_registered(self):
        client = _reload_client()

        config = client.MODEL_CONFIGS["deepseek-judge"]

        self.assertEqual(config.url, "https://api.deepseek.com")
        self.assertEqual(config.model_name, "deepseek-v4-flash")
        self.assertEqual(config.api_key, "test-deepseek-key")
        self.assertEqual(config.temperature, 0)
        self.assertEqual(config.max_tokens, 1024)

    def test_qwen4b_default_generation_tokens_do_not_equal_context_length(self):
        client = _reload_client()

        config = client.MODEL_CONFIGS["Qwen3-4B"]
        kwargs = client._build_chat_completion_kwargs(
            config,
            messages=[{"role": "user", "content": "hi"}],
            temperature=config.temperature,
            top_p=config.top_p,
            max_tokens=config.max_tokens,
        )

        self.assertEqual(config.max_len, 32768)
        self.assertEqual(kwargs["max_tokens"], 2048)

    def test_deepseek_request_omits_vllm_extra_body(self):
        client = _reload_client()
        config = client.MODEL_CONFIGS["deepseek-judge"]

        kwargs = client._build_chat_completion_kwargs(
            config,
            messages=[{"role": "user", "content": "hi"}],
            temperature=0,
            top_p=0.8,
            max_tokens=128,
        )

        self.assertNotIn("extra_body", kwargs)

    def test_local_vllm_request_keeps_vllm_extra_body(self):
        client = _reload_client()
        config = client.MODEL_CONFIGS["Qwen3-4B"]

        kwargs = client._build_chat_completion_kwargs(
            config,
            messages=[{"role": "user", "content": "hi"}],
            temperature=0,
            top_p=0.8,
            max_tokens=128,
        )

        self.assertEqual(
            kwargs["extra_body"]["chat_template_kwargs"],
            {"enable_thinking": config.think_bool},
        )
        self.assertEqual(kwargs["extra_body"]["top_k"], config.top_k)
        self.assertEqual(kwargs["extra_body"]["min_p"], config.min_p)


if __name__ == "__main__":
    unittest.main()
