import re
import unittest
from pathlib import Path

import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[1]


class SFTPipelineConfigTest(unittest.TestCase):
    def test_sft_yaml_uses_local_model_and_project_output(self):
        config = yaml.safe_load((PROJECT_ROOT / "training/sft_zh_react.yaml").read_text())

        self.assertEqual(
            config["model_name_or_path"],
            str(PROJECT_ROOT / "Qwen/Qwen3-4B"),
        )
        self.assertTrue(Path(config["model_name_or_path"]).is_dir())
        self.assertEqual(
            config["output_dir"],
            str(PROJECT_ROOT / "training/outputs/qwen3-4b-sft-zh-react"),
        )
        self.assertEqual(config["dataset"], "financial_agent_zh_react")
        self.assertEqual(config["dataset_dir"], str(PROJECT_ROOT / "LLaMA-Factory/data"))
        self.assertNotIn("${", config["dataset_dir"])
        self.assertTrue((Path(config["dataset_dir"]) / "dataset_info.json").is_file())

    def test_pipeline_defaults_match_two_gpu_machine(self):
        script = (PROJECT_ROOT / "training/sft_pipeline.sh").read_text()

        defaults = dict(re.findall(r"^([A-Z_]+)=\$\{\d:-(.*?)\}$", script, re.MULTILINE))

        self.assertEqual(defaults["TRAIN_GPU"], "0")
        self.assertEqual(defaults["VLLM_GPU"], "0")
        self.assertEqual(defaults["RETRIEVAL_GPU"], "1")
        self.assertIn('YAML_PATH="${YAML_PATH:-training/sft_zh_react.yaml}"', script)
        self.assertIn('BASE_MODEL="${BASE_MODEL:-', script)
        self.assertIn('OUTPUT_DIR="${OUTPUT_DIR:-${PROJECT_DIR}/training/outputs/', script)
        self.assertIn('EVAL_DATA_DIR="${EVAL_DATA_DIR:-data/financial_eval}"', script)
        self.assertIn(
            'VERL_PYTHON="${VERL_PYTHON:-/mnt/data/LRJ/envs/verl/bin/python}"',
            script,
        )

    def test_pipeline_uses_absolute_paths_for_lora_export(self):
        script = (PROJECT_ROOT / "training/sft_pipeline.sh").read_text()

        self.assertIn('mapfile -t CKPT_DIRS < <(find "$OUTPUT_DIR"', script)
        self.assertIn('adapter_name_or_path: $ckpt_dir', script)
        self.assertIn('export_dir: $merge_dir', script)
        self.assertIn('set -o pipefail', script)

    def test_cleanup_tolerates_no_matching_vllm_processes(self):
        script = (PROJECT_ROOT / "training/sft_pipeline.sh").read_text()

        self.assertIn("EngineCore.*vllm\" | grep -v grep | awk '{print $2}' || true)", script)
        self.assertIn("grep -v defunct | awk '{print $2}' || true)", script)

    def test_pipeline_does_not_require_root_cache_permissions(self):
        script = (PROJECT_ROOT / "training/sft_pipeline.sh").read_text()

        self.assertNotIn("/root/.cache/huggingface", script)
        self.assertIn("HF_DATASETS_CACHE", script)

    def test_pipeline_sources_env_before_python_steps(self):
        script = (PROJECT_ROOT / "training/sft_pipeline.sh").read_text()

        self.assertIn('if [ -f "$PROJECT_DIR/.env" ]; then', script)
        self.assertIn('. "$PROJECT_DIR/.env"', script)
        self.assertIn('echo "  Judge model: ${JUDGE_LLM_MODEL:-gpt-oss-120b}"', script)

    def test_pipeline_reruns_empty_eval_results(self):
        script = (PROJECT_ROOT / "training/sft_pipeline.sh").read_text()

        self.assertIn("result_has_predictions()", script)
        self.assertIn('echo "  [RERUN] $label existing result has empty predictions"', script)
        self.assertIn('rm -f "$result_file" "${result_file%.json}_judged.json"', script)

    def test_pipeline_waits_for_chat_completion_before_eval(self):
        script = (PROJECT_ROOT / "training/sft_pipeline.sh").read_text()

        self.assertIn('VLLM_MAX_MODEL_LEN="${VLLM_MAX_MODEL_LEN:-8192}"', script)
        self.assertIn('VLLM_GPU_MEMORY_UTILIZATION="${VLLM_GPU_MEMORY_UTILIZATION:-0.85}"', script)
        self.assertIn('wait_for_vllm_ready()', script)
        self.assertIn('/v1/chat/completions', script)
        self.assertIn('--max-model-len $VLLM_MAX_MODEL_LEN', script)
        self.assertIn('--gpu-memory-utilization $VLLM_GPU_MEMORY_UTILIZATION', script)
        self.assertIn('--enforce-eager', script)
        self.assertIn('tail -n 80 "tmp/vllm_eval_${label}.log"', script)


if __name__ == "__main__":
    unittest.main()
