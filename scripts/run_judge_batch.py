#!/usr/bin/env python3
"""Run offline LLM judge on one or more evaluation result files."""
import argparse
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from threading import Lock


sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def _load_gold_maps(data_dir: str | None) -> tuple[dict[str, list], dict[str, dict]]:
    if not data_dir:
        return {}, {}

    data_path = Path(data_dir)
    qa_path = data_path / "qa_pairs.json"
    corpus_path = data_path / "corpus.json"
    hops_by_question: dict[str, list] = {}
    corpus_by_chunk: dict[str, dict] = {}

    if qa_path.is_file():
        qa_pairs = json.loads(qa_path.read_text(encoding="utf-8"))
        hops_by_question = {
            qa.get("final_question", ""): qa.get("hops", [])
            for qa in qa_pairs
            if qa.get("final_question")
        }

    if corpus_path.is_file():
        corpus = json.loads(corpus_path.read_text(encoding="utf-8"))
        corpus_by_chunk = {
            item.get("chunk_id", ""): item
            for item in corpus
            if item.get("chunk_id")
        }

    return hops_by_question, corpus_by_chunk


def _gold_docs_text(question: str, hops_by_question: dict[str, list], corpus_by_chunk: dict[str, dict]) -> str:
    parts = []
    for hop in hops_by_question.get(question, []):
        chunk_id = hop.get("doc_chunk_id", "")
        doc = corpus_by_chunk.get(chunk_id, {})
        title = doc.get("title", "")
        text = doc.get("text") or hop.get("answer", "")
        hop_idx = hop.get("hop_idx", "?")
        if text:
            parts.append(f"[Gold doc {hop_idx}] {title}\n{text}")
    return "\n\n".join(parts)


def _avg(samples: list[dict], key: str) -> float | None:
    values = [float(sample[key]) for sample in samples if key in sample]
    if not values:
        return None
    return round(sum(values) / len(values), 3)


def judge_result_file(result_file: str, workers: int = 1, lang: str | None = None, data_dir: str | None = None) -> str:
    from evaluation.llm_judge import (
        judge_answer_correctness,
        judge_context_precision,
        judge_faithfulness,
    )

    result_path = Path(result_file)
    data = json.loads(result_path.read_text(encoding="utf-8"))
    samples = data.get("results", [])
    if not isinstance(samples, list):
        raise ValueError(f"{result_file} does not contain a results list")

    hops_by_question, corpus_by_chunk = _load_gold_maps(data_dir)
    print(f"[judge] {result_file}: {len(samples)} samples, workers={workers}")

    done = 0
    done_lock = Lock()

    def _judge_one(sample: dict) -> None:
        nonlocal done
        question = sample.get("question", "")
        prediction = sample.get("prediction", sample.get("pred", ""))
        gold = sample.get("gold", "")
        evidence_text = sample.get("evidence_text", "")

        if "judge_correctness" not in sample:
            sample["judge_correctness"] = round(
                judge_answer_correctness(question, prediction, gold, lang=lang),
                3,
            )

        if evidence_text.strip() and "judge_faithfulness" not in sample:
            sample["judge_faithfulness"] = round(
                judge_faithfulness(question, prediction, evidence_text, lang=lang),
                3,
            )

        gold_docs = _gold_docs_text(question, hops_by_question, corpus_by_chunk)
        if evidence_text.strip() and gold_docs.strip() and "judge_ctx_precision" not in sample:
            sample["judge_ctx_precision"] = round(
                judge_context_precision(question, evidence_text, gold_docs, lang=lang),
                3,
            )

        with done_lock:
            done += 1
            if done == 1 or done % 20 == 0 or done == len(samples):
                print(f"  [{done}/{len(samples)}]")

    if workers > 1:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = [pool.submit(_judge_one, sample) for sample in samples]
            for future in as_completed(futures):
                future.result()
    else:
        for sample in samples:
            _judge_one(sample)

    summary = data.setdefault("summary", {})
    avg_correctness = _avg(samples, "judge_correctness")
    avg_faithfulness = _avg(samples, "judge_faithfulness")
    avg_ctx_precision = _avg(samples, "judge_ctx_precision")
    if avg_correctness is not None:
        summary["avg_judge_correctness"] = avg_correctness
    if avg_faithfulness is not None:
        summary["avg_judge_faithfulness"] = avg_faithfulness
    if avg_ctx_precision is not None:
        summary["avg_judge_ctx_precision"] = avg_ctx_precision

    out_path = result_path.with_name(f"{result_path.stem}_judged.json")
    out_path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[judge] saved: {out_path}")
    return str(out_path)


def judge_files(result_files: list[str], workers: int = 1, lang: str | None = None, data_dir: str | None = None) -> list[str]:
    return [
        judge_result_file(path, workers=workers, lang=lang, data_dir=data_dir)
        for path in result_files
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description="Run LLM judge on evaluation result files")
    parser.add_argument("result_files", nargs="+", help="JSON result files from evaluation/run_eval.py")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--lang", choices=["en", "zh"], default=None)
    parser.add_argument("--data-dir", default="data/financial_eval")
    args = parser.parse_args()

    judge_files(args.result_files, workers=args.workers, lang=args.lang, data_dir=args.data_dir)


if __name__ == "__main__":
    main()
