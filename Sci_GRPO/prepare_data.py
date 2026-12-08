"""Materialize three benchmark sources into compact standalone RL JSONL files."""
from __future__ import annotations
import argparse, json, shutil
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
SOURCES = {
    "positive": ("prompts_by_split.json", "model_answers_by_split.checkpoint.jsonl"),
    "negative": ("prompts_by_split_negative.json", "model_answers_by_split_negative.checkpoint.jsonl"),
    "soft_negative": ("prompts_by_split_soft_negative.json", "model_answers_by_split_soft_negative.checkpoint.jsonl"),
}
WARM_START_MODEL = "gpt-5.5"
WARM_START_SOURCE = "soft_negative"
WARM_START_PROMPTS = "prompts_by_split_soft_negative.json"
WARM_START_ANSWERS = "model_answers_by_split_soft_negative.checkpoint.jsonl"
WARM_START_SPLITS = (
    "train_RL", "test_RL", "train_Reward", "validation_Reward", "test_Reward",
)

def selected_answers(path: Path, model_name: str = "olmo_3_7B_Instruct") -> dict[tuple[str, int], dict]:
    result = {}
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip(): continue
            row = json.loads(line)
            if (row.get("split") in {"train_RL", "test_RL"} and row.get("task") == "summarization"
                    and row.get("model_name") == model_name and row.get("prompt_number") == 1
                    and isinstance(row.get("answer"), str)):
                result[(row["split"], int(row["record_index"]))] = row
    return result

def load_prompts(path: Path, splits: tuple[str, ...] = ("train_RL", "test_RL")) -> dict:
    try: import ijson
    except ImportError:
        all_splits = json.loads(path.read_text(encoding="utf-8"))["splits"]
        return {split: all_splits[split] for split in splits}
    output = {}
    with path.open("rb") as handle:
        for split in splits:
            output[split] = {"summarization": list(ijson.items(handle, f"splits.{split}.summarization.item"))}
            handle.seek(0)
    return output

def iter_rows(benchmark_dir: Path):
    for source, (prompt_name, answer_name) in SOURCES.items():
        answers = selected_answers(benchmark_dir / answer_name)
        prompts = load_prompts(benchmark_dir / prompt_name)
        for (split, index), answer in answers.items():
            records = prompts[split]["summarization"]
            if not 0 <= index < len(records): raise IndexError(f"{source} {split} index={index}")
            prompt = records[index].get("prompt_1")
            if not isinstance(prompt, str) or not prompt.strip(): raise ValueError("Missing prompt_1")
            yield {"split": split, "source": source, "record_index": index, "prompt": prompt,
                   "reference_answer": answer["answer"], "prompt_hash": answer.get("prompt_hash")}

def iter_warm_start_rows(benchmark_dir: Path):
    """Yield all benchmark prompt/target pairs whose targets were written by GPT-5.5."""
    answers = {}
    with (benchmark_dir / WARM_START_ANSWERS).open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            if (
                row.get("split") in WARM_START_SPLITS
                and row.get("task") == "summarization"
                and row.get("model_name") == WARM_START_MODEL
                and row.get("prompt_number") == 1
                and isinstance(row.get("answer"), str)
                and row["answer"].strip()
            ):
                answers[(row["split"], int(row["record_index"]))] = row
    prompts = load_prompts(benchmark_dir / WARM_START_PROMPTS, WARM_START_SPLITS)
    for (split, index), answer in sorted(answers.items()):
        records = prompts[split]["summarization"]
        if not 0 <= index < len(records):
            raise IndexError(f"{WARM_START_SOURCE} {split} index={index}")
        prompt = records[index].get("prompt_1")
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError(f"Missing prompt_1 for {WARM_START_SOURCE} {split} index={index}")
        yield {
            "split": split,
            "source": WARM_START_SOURCE,
            "record_index": index,
            "prompt": prompt,
            "reference_answer": answer["answer"],
            "prompt_hash": answer.get("prompt_hash"),
            "target_model": WARM_START_MODEL,
        }

def copy_reward_assets(source: Path, destination: Path) -> None:
    destination.mkdir(parents=True, exist_ok=True)
    run = source / "runs" / "modernbert_regularized"
    for name in ("joint_deberta.pt", "conformal.json"):
        shutil.copy2(run / name, destination / name)
    shutil.copytree(run / "tokenizer", destination / "tokenizer", dirs_exist_ok=True)
    for name in ("claim_catalog.json", "scincl_claim_embeddings.pkl"):
        shutil.copy2(source / "data" / name, destination / name)

def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--benchmark-dir", type=Path, default=ROOT / "Benchmark_design")
    p.add_argument("--reward-model-dir", type=Path, default=ROOT / "Reward_model_final_design_bert")
    p.add_argument("--output-dir", type=Path, default=HERE / "data")
    p.add_argument("--skip-reward-assets", action="store_true")
    p.add_argument("--warm-start-only", action="store_true",
                   help="only materialize the GPT-5.5 warm-start SFT dataset")
    args = p.parse_args(); args.output_dir.mkdir(parents=True, exist_ok=True)
    counts = {}
    if not args.warm_start_only:
        handles = {s: (args.output_dir / ("train.jsonl" if s == "train_RL" else "test.jsonl")).open("w", encoding="utf-8") for s in ("train_RL", "test_RL")}
        counts = {s: {source: 0 for source in SOURCES} for s in handles}
        try:
            for row in iter_rows(args.benchmark_dir):
                handles[row["split"]].write(json.dumps(row, ensure_ascii=False) + "\n")
                counts[row["split"]][row["source"]] += 1
        finally:
            for handle in handles.values(): handle.close()
    warm_start_path = args.output_dir / "warm_start_gpt55_train.jsonl"
    warm_start_count = 0
    with warm_start_path.open("w", encoding="utf-8") as handle:
        for row in iter_warm_start_rows(args.benchmark_dir):
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
            warm_start_count += 1
    if not warm_start_count:
        raise ValueError(f"No {WARM_START_MODEL} warm-start answers found")
    if not args.warm_start_only:
        if not args.skip_reward_assets:
            copy_reward_assets(args.reward_model_dir, HERE / "reward_model_assets")
        (args.output_dir / "manifest.json").write_text(json.dumps(counts, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({**counts, "warm_start_sft": {
        "count": warm_start_count,
        "target_model": WARM_START_MODEL,
        "path": str(warm_start_path),
    }}, indent=2))

if __name__ == "__main__": main()
