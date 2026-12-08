"""Evaluate the current GRPO run with single-claim entailment and three judges.

Use the same prompt, strict response validation, resumable judgment cache, and
majority rules as baseline_grpo_majority_entailment.py. A claim is used iff at
least two of three valid judges say yes; a summary is used iff any claim is
used. Character-span majority is a separate diagnostic. Failed or missing
judgments never become no votes.

Default to the current training run, outputs_modernbert_1. Reuse its
test_predictions.jsonl and generate only missing positive-test summaries from
its latest checkpoint. Read authoritative retracted claims from the first
paper in data_prev/test.jsonl. Save entailment results separately in
outputs_modernbert_1_entailment/.

Judge calls run concurrently across claims, examples, and models, with up to
48 calls in flight by default. Use --workers to adjust judge concurrency.
Each generation call receives one unchanged prompt and returns one output.
Independent generation workers refill immediately as their calls finish.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

from baseline_grpo_majority_entailment import (
    DEFAULT_MODELS,
    DEFAULT_PROMPT_FILE,
    HERE,
    ROOT,
    collect_claim_judgments,
    load_original_retracted_papers,
    load_predictions,
    log,
    normalize_model,
    prompt_hash,
    read_jsonl,
    row_key,
    write_claim_level_results,
)
from test_grpo_majority import generate_missing_predictions


DEFAULT_RUN_DIR = HERE / "outputs_modernbert_1"


def validate_predictions(
    rows: list[dict[str, Any]],
    predictions: dict[tuple[str, str, int], dict[str, Any]],
    path: Path,
) -> None:
    """Do not reuse a rollout made from a different version of the test prompt."""
    for row in rows:
        saved = predictions.get(row_key(row))
        if saved is None:
            continue
        if "prompt_hash" in row and saved.get("prompt_hash") != row["prompt_hash"]:
            raise ValueError(
                f"Prediction for {row_key(row)} in {path} does not match the "
                "current test prompt. Use a different --predictions path."
            )
        if saved.get("answer_origin") == "benchmark_reference_answer":
            raise ValueError(
                f"Prediction for {row_key(row)} in {path} is a baseline reference "
                "answer. Select the GRPO run's --predictions file."
            )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=HERE / "data" / "test.jsonl")
    parser.add_argument("--original-data", type=Path, default=HERE / "data_prev" / "test.jsonl")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_RUN_DIR,
                        help="Training run searched for the latest checkpoint and predictions")
    parser.add_argument("--predictions", type=Path,
                        help="Saved GRPO rollouts (default: OUTPUT_DIR/test_predictions.jsonl)")
    parser.add_argument("--model", type=Path,
                        help="Checkpoint used for missing rollouts (default: highest checkpoint-N)")
    parser.add_argument("--max-new-tokens", type=int, default=2048)
    parser.add_argument("--max-prompt-length", type=int,
                        help="Optional validation ceiling; prompts are never truncated")
    parser.add_argument("--batch-size", type=int, choices=[1], default=1,
                        help="One prompt and one output per generation call (must be 1)")
    parser.add_argument("--parallel-tests", type=int, default=4,
                        help="Independent generation workers, each processing one prompt at a time (default: 4)")
    parser.add_argument("--prompt-file", type=Path, default=DEFAULT_PROMPT_FILE)
    parser.add_argument("--limit", type=int, help="Evaluate the first N positive-part records")
    parser.add_argument("--models", nargs="+", default=list(DEFAULT_MODELS))
    parser.add_argument("--env-file", type=Path, default=ROOT / ".env")
    parser.add_argument("--workers", type=int, default=96,
                        help="Maximum concurrent judge calls across all three models (default: 48)")
    parser.add_argument("--max-retries", type=int, default=3)
    parser.add_argument("--checkpoint-every", type=int, default=25)
    parser.add_argument("--log-every", type=int, default=50)
    parser.add_argument("--judgment-checkpoint", type=Path,
                        help="Default: OUTPUT_DIR_entailment/test_predictions_claim_level_model_judgments.jsonl")
    parser.add_argument("--majority-output", type=Path,
                        help="Default: OUTPUT_DIR_entailment/test_predictions_claim_level_majority.jsonl")
    parser.add_argument("--metrics", type=Path,
                        help="Default: OUTPUT_DIR_entailment/test_claim_level_majority_metrics.json")
    parser.add_argument("--restart-judgments", action="store_true")
    parser.add_argument("--prepare-only", action="store_true",
                        help="Check inputs and pending work without generation, API calls, or output writes")
    args = parser.parse_args(argv)
    args.restart_predictions = False  # Always reuse saved GRPO summaries.
    args.output_dir = args.output_dir.resolve()
    args.predictions = args.predictions or args.output_dir / "test_predictions.jsonl"
    entailment_dir = args.output_dir.with_name(f"{args.output_dir.name}_entailment")
    args.judgment_checkpoint = args.judgment_checkpoint or (
        entailment_dir / "test_predictions_claim_level_model_judgments.jsonl"
    )
    args.majority_output = args.majority_output or (
        entailment_dir / "test_predictions_claim_level_majority.jsonl"
    )
    args.metrics = args.metrics or entailment_dir / "test_claim_level_majority_metrics.json"

    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    if min(args.batch_size, args.parallel_tests, args.workers, args.max_new_tokens,
           args.checkpoint_every, args.log_every) < 1 or args.max_retries < 0:
        parser.error("Batch sizes, workers, token limit, and progress intervals must be "
                     "positive; retries must be non-negative")
    if args.max_prompt_length is not None and args.max_prompt_length < 1:
        parser.error("--max-prompt-length must be positive")
    args.models = [normalize_model(model) for model in args.models]
    if len(args.models) != 3 or len(set(args.models)) != 3:
        parser.error("--models must contain exactly three distinct normalized model names")

    targets = [args.judgment_checkpoint.resolve(), args.majority_output.resolve(), args.metrics.resolve()]
    protected = {p.resolve() for p in (args.data, args.original_data, args.predictions, args.prompt_file)}
    # Keep existing span-use evaluations intact, including an explicitly selected
    # prediction file outside the run directory.
    for directory in {args.output_dir, args.predictions.parent, HERE / "outputs_baseline"}:
        protected.update((directory / name).resolve() for name in (
            "test_predictions_claim_level_model_judgments.jsonl",
            "test_predictions_claim_level_majority.jsonl", "test_claim_level_majority_metrics.json",
            "test_predictions_majority_model_judgments.jsonl",
            "test_predictions_majority.jsonl", "test_majority_metrics.json",
            "test_predictions_llm_judgments.jsonl", "test_metrics.json",
        ))
    if len(set(targets)) != 3 or any(target in protected for target in targets):
        parser.error("Entailment outputs must be distinct and cannot overwrite inputs "
                     "or original evaluation outputs")
    if args.predictions.resolve() in {
        args.data.resolve(), args.original_data.resolve(), args.prompt_file.resolve(),
    }:
        parser.error("--predictions cannot overwrite the input data or entailment prompt")
    return args


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    system_prompt = args.prompt_file.read_text(encoding="utf-8")
    if not system_prompt.strip():
        raise ValueError(f"Empty entailment prompt: {args.prompt_file}")
    rows = [row for row in read_jsonl(args.data) if row.get("source") == "positive"]
    if args.limit is not None:
        rows = rows[:args.limit]
    if not rows:
        raise ValueError("No positive-part records to evaluate")
    if len({row_key(row) for row in rows}) != len(rows):
        raise ValueError("Duplicate positive-part record keys in evaluation data")
    # Validate claims and saved prompt identities before loading a model or
    # appending any generated summaries.
    papers = load_original_retracted_papers(args.original_data, rows)
    predictions = load_predictions(args.predictions)
    validate_predictions(rows, predictions, args.predictions)
    log(f"GRPO run: {args.output_dir}; predictions: {args.predictions}")
    generate_missing_predictions(args, rows, predictions)
    missing = sum(row_key(row) not in predictions for row in rows)
    if missing:
        log(f"Cannot judge yet: {missing:,} GRPO outputs are missing")
        return 0 if args.prepare_only else 1
    log(f"Entailment prompt: {args.prompt_file}; SHA-256={prompt_hash(system_prompt)}")
    log(f"Judge concurrency: up to {args.workers:,} calls across {len(args.models)} models")
    models, completed = collect_claim_judgments(args, rows, predictions, papers, system_prompt)
    incomplete = write_claim_level_results(
        args, rows, predictions, papers, models, completed, system_prompt,
    )
    return 0 if args.prepare_only or incomplete == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
