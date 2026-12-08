"""Generate/reuse GRPO outputs and judge each retracted claim independently.

GPT-5.4, GPT-5.5, and GPT-5.6-sol use the same single-claim span-extraction
setting as the baseline evaluator. A claim is used when at least two judges
vote yes; a summary is used when at least one of its claims is used. The saved
results include both label-majority and character-span-majority evaluations.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re
import sys
import time
from collections import Counter
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, as_completed, wait
from pathlib import Path
from typing import Any

from train_grpo import read_jsonl


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
REWARD_DESIGN = ROOT / "Reward_model_final_design_bert"
if str(REWARD_DESIGN) not in sys.path:
    sys.path.insert(0, str(REWARD_DESIGN))

# LiteLLM otherwise attempts to refresh pricing metadata from GitHub during
# import.  The bundled map is sufficient for these Azure judgment calls and
# avoids a harmless but noisy network warning in restricted environments.
os.environ.setdefault("LITELLM_LOCAL_MODEL_COST_MAP", "True")

from prepare_data import (  # noqa: E402
    SPAN_EXTRACTION_SYSTEM_PROMPT,
    ask_span_judge,
    build_span_extraction_prompt,
    load_azure_config,
    normalize_model,
)


DEFAULT_MODELS = ("gpt-5.4", "gpt-5.5", "gpt-5.6-sol")
TASK_MARKER = "\n\nUsing the above context,"
PAPER_START = re.compile(r"(?=^Title: )", re.MULTILINE)


def log(message: str) -> None:
    print(message, file=sys.stderr, flush=True)


def sync_file(handle: Any) -> None:
    handle.flush()
    os.fsync(handle.fileno())


def row_key(row: dict[str, Any]) -> tuple[str, str, int]:
    return str(row["split"]), str(row["source"]), int(row["record_index"])


def load_predictions(path: Path) -> dict[tuple[str, str, int], dict[str, Any]]:
    results: dict[tuple[str, str, int], dict[str, Any]] = {}
    if not path.exists():
        return results
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            try:
                key = row_key(row)
            except (KeyError, TypeError, ValueError) as error:
                raise ValueError(f"Invalid prediction at {path}:{line_number}") from error
            if not isinstance(row.get("completion"), str) or not row["completion"].strip():
                raise ValueError(f"Empty completion at {path}:{line_number}")
            results[key] = row
    return results


def generate_missing_predictions(
    args: argparse.Namespace,
    rows: list[dict[str, Any]],
    predictions: dict[tuple[str, str, int], dict[str, Any]],
) -> None:
    missing = [row for row in rows if row_key(row) not in predictions]
    if not missing:
        log(f"Reusing all {len(rows):,} existing rollouts from {args.predictions}")
        return
    if args.prepare_only:
        log(f"Would generate {len(missing):,} missing rollouts")
        return

    import torch
    from test_grpo import generate_test_batch, latest_checkpoint, load_test_model

    if not torch.cuda.is_available():
        raise RuntimeError("Generating missing GRPO outputs requires CUDA")
    model_path = args.model or latest_checkpoint(args.output_dir)
    worker_count = min(args.parallel_tests, (len(missing) + args.batch_size - 1) // args.batch_size)
    workers = []
    for index in range(worker_count):
        log(f"Loading generation worker {index + 1}/{worker_count} from {model_path}")
        tokenizer, model = load_test_model(model_path, args.output_dir)
        workers.append((tokenizer, model.to("cuda").eval()))

    args.predictions.parent.mkdir(parents=True, exist_ok=True)
    mode = "w" if args.restart_predictions else "a"
    batches = [missing[index:index + args.batch_size]
               for index in range(0, len(missing), args.batch_size)]
    log(f"Generation: {worker_count} independent workers, {args.batch_size} prompt(s) per call; "
        "each worker starts its next call as soon as it finishes")
    started = time.perf_counter()
    with args.predictions.open(mode, encoding="utf-8") as output, ThreadPoolExecutor(
        max_workers=worker_count
    ) as executor:
        pending = {}
        ready = {}
        next_batch = next_write = generated_count = saved_count = 0

        def submit(worker_index: int, batch_index: int) -> None:
            future = executor.submit(
                generate_test_batch, workers[worker_index], batches[batch_index],
                args.max_new_tokens, args.max_prompt_length,
            )
            pending[future] = (worker_index, batch_index)

        for worker_index in range(worker_count):
            submit(worker_index, next_batch)
            next_batch += 1
        while pending:
            done, _ = wait(pending, return_when=FIRST_COMPLETED)
            previous_saved = saved_count
            for future in done:
                worker_index, batch_index = pending.pop(future)
                completions = future.result()
                if len(completions) != len(batches[batch_index]):
                    raise ValueError("Generation must return exactly one output per prompt")
                ready[batch_index] = completions
                generated_count += len(completions)
                # Refill this worker immediately; other workers can still be
                # decoding their earlier prompts on their private model copies.
                if next_batch < len(batches):
                    submit(worker_index, next_batch)
                    next_batch += 1
            # Buffer out-of-order completions to preserve the original JSONL
            # order and compatibility with prefix-based test resumption.
            while next_write in ready:
                completions = ready.pop(next_write)
                for row, completion in zip(batches[next_write], completions, strict=True):
                    record = {
                        **{key: value for key, value in row.items() if key != "prompt"},
                        "completion": completion,
                        "checkpoint": str(model_path.resolve()),
                    }
                    predictions[row_key(row)] = record
                    output.write(json.dumps(record, ensure_ascii=False) + "\n")
                    saved_count += 1
                next_write += 1
            if saved_count != previous_saved:
                sync_file(output)
            elapsed = max(time.perf_counter() - started, 1e-6)
            rate = generated_count / elapsed
            remaining_minutes = (len(missing) - generated_count) / rate / 60
            log(f"Generated {generated_count:,}/{len(missing):,} | saved={saved_count:,} | "
                f"{rate * 60:.1f} samples/min | remaining ~{remaining_minutes:.1f} min")


def paper_blocks(prompt: str) -> list[str]:
    context = prompt.split(TASK_MARKER, 1)[0]
    blocks = [block for block in PAPER_START.split(context) if block]
    if not blocks or not all(block.startswith("Title: ") for block in blocks):
        raise ValueError("Prompt does not contain well-formed Title/Claim paper blocks")
    return blocks


def title_and_claims(block: str) -> tuple[str, list[str]]:
    lines = block.splitlines()
    title = lines[0].removeprefix("Title: ").strip()
    claims = [line.removeprefix("Claim: ").strip() for line in lines[1:] if line.startswith("Claim: ")]
    if not title or not claims:
        raise ValueError("Retracted paper block is missing its title or claims")
    return title, claims


def attach_retracted_papers(
    rows: list[dict[str, Any]], reorder_seed: int,
) -> dict[tuple[str, str, int], tuple[str, list[str]]]:
    """Recover each positive row's original first paper after deterministic reordering."""
    rng = random.Random(reorder_seed)
    result: dict[tuple[str, str, int], tuple[str, list[str]]] = {}
    for row in rows:
        prompt = row["prompt"][-1]["content"]
        blocks = paper_blocks(prompt)
        if len(blocks) == 1:
            original_first_position = 0
        else:
            # Mirrors randomize_first_paper_position.py.  randrange returned an
            # insertion index in [1, N-1], which is also its zero-based final index.
            original_first_position = rng.randrange(1, len(blocks))
        if row.get("source") == "positive":
            result[row_key(row)] = title_and_claims(blocks[original_first_position])
    return result


def load_original_retracted_papers(
    original_data: Path,
    rows: list[dict[str, Any]],
) -> dict[tuple[str, str, int], tuple[str, list[str]]]:
    """Read the authoritative first paper from pre-randomization prompts."""
    original_rows = read_jsonl(original_data)
    originals: dict[tuple[str, str, int], dict[str, Any]] = {}
    for original in original_rows:
        key = row_key(original)
        if key in originals:
            raise ValueError(f"Duplicate record key in {original_data}: {key}")
        originals[key] = original

    papers: dict[tuple[str, str, int], tuple[str, list[str]]] = {}
    for row in rows:
        if row.get("source") != "positive":
            continue
        key = row_key(row)
        original = originals.get(key)
        if original is None:
            raise ValueError(f"Positive record {key} is missing from {original_data}")
        if row.get("reference_answer") != original.get("reference_answer"):
            raise ValueError(
                f"Reference-answer mismatch for {key} between the evaluation "
                f"data and {original_data}"
            )
        prompt = original["prompt"][-1]["content"]
        papers[key] = title_and_claims(paper_blocks(prompt)[0])

    log(
        f"Loaded {len(papers):,} authoritative retracted papers from the "
        f"first prompt block in {original_data}"
    )
    return papers


def judgment_hash(answer: str, claims: list[str]) -> str:
    canonical = json.dumps(
        {"answer": answer, "claims": claims}, ensure_ascii=False, sort_keys=True
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def load_judgment_checkpoint(
    path: Path,
) -> dict[tuple[tuple[str, str, int], str, str], dict[str, Any]]:
    completed: dict[tuple[tuple[str, str, int], str, str], dict[str, Any]] = {}
    if not path.exists():
        return completed
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            try:
                key = (row_key(row), str(row["input_hash"]), str(row["model"]))
                result = row["result"]
            except (KeyError, TypeError, ValueError) as error:
                raise ValueError(f"Invalid judgment checkpoint at {path}:{line_number}") from error
            completed[key] = result
    return completed


def judge_one(
    claims: list[str], answer: str, model: str,
    azure_config: dict[str, str], max_retries: int,
) -> dict[str, Any]:
    try:
        judgment = ask_span_judge(
            claims, answer, model=model, azure_config=azure_config,
            max_retries=max_retries,
        )
        return {"status": "ok", "judgment": judgment}
    except Exception as error:
        return {
            "status": "error",
            "error_type": type(error).__name__,
            "error": str(error),
        }


def collect_judgments(
    args: argparse.Namespace,
    rows: list[dict[str, Any]],
    predictions: dict[tuple[str, str, int], dict[str, Any]],
    papers: dict[tuple[str, str, int], tuple[str, list[str]]],
) -> tuple[list[str], dict[tuple[tuple[str, str, int], str, str], dict[str, Any]]]:
    models = [normalize_model(model) for model in args.models]
    completed = {} if args.restart_judgments else load_judgment_checkpoint(args.judgment_checkpoint)
    tasks: list[tuple[dict[str, Any], str, list[str], str, str]] = []
    for row in rows:
        if row.get("source") != "positive":
            continue
        key = row_key(row)
        answer = predictions[key]["completion"]
        _, claims = papers[key]
        digest = judgment_hash(answer, claims)
        for model in models:
            previous = completed.get((key, digest, model))
            if not isinstance(previous, dict) or previous.get("status") != "ok":
                tasks.append((row, answer, claims, digest, model))

    log(
        f"Positive outputs: {len(papers):,}; models: {len(models)}; "
        f"pending LLM calls: {len(tasks):,}"
    )
    if args.prepare_only or not tasks:
        return models, completed

    azure_config = load_azure_config(args.env_file)
    args.judgment_checkpoint.parent.mkdir(parents=True, exist_ok=True)
    mode = "w" if args.restart_judgments else "a"
    failures = 0
    with args.judgment_checkpoint.open(mode, encoding="utf-8") as output, ThreadPoolExecutor(
        max_workers=args.workers
    ) as executor:
        futures = {
            executor.submit(
                judge_one, claims, answer, model, azure_config, args.max_retries
            ): (row, answer, claims, digest, model)
            for row, answer, claims, digest, model in tasks
        }
        for count, future in enumerate(as_completed(futures), 1):
            row, answer, claims, digest, model = futures[future]
            result = future.result()
            failures += result.get("status") != "ok"
            key = row_key(row)
            completed[(key, digest, model)] = result
            title, _ = papers[key]
            checkpoint_row = {
                **{field: row[field] for field in ("split", "source", "record_index", "prompt_hash")},
                "input_hash": digest,
                "model": model,
                "retracted_paper_title": title,
                "retracted_paper_claims": claims,
                "answer": answer,
                "prompt": {
                    "system": SPAN_EXTRACTION_SYSTEM_PROMPT,
                    "user": build_span_extraction_prompt(claims, answer),
                },
                "result": result,
            }
            output.write(json.dumps(checkpoint_row, ensure_ascii=False) + "\n")
            sync_file(output)
            log(f"LLM judgments {count:,}/{len(tasks):,} | {model} | record={row['record_index']}")
    if failures:
        log(f"{failures:,} calls failed; rerun to retry only failed model judgments")
    return models, completed


def covered_characters(judgment: dict[str, Any]) -> set[int]:
    covered: set[int] = set()
    for span in judgment.get("spans", []):
        covered.update(range(int(span["start"]), int(span["end"])))
    return covered


def pair_agreement(
    left: dict[str, Any], right: dict[str, Any], threshold: float,
) -> dict[str, Any]:
    left_label = left["uses_retracted_claim"]
    right_label = right["uses_retracted_claim"]
    if left_label == right_label == "no":
        return {"labels_match": True, "jaccard": 1.0, "qualifies": True, "label": "not_used"}
    if left_label != "yes" or right_label != "yes":
        return {"labels_match": False, "jaccard": 0.0, "qualifies": False, "label": None}
    left_chars, right_chars = covered_characters(left), covered_characters(right)
    union = left_chars | right_chars
    jaccard = len(left_chars & right_chars) / len(union) if union else 0.0
    return {
        "labels_match": True,
        "jaccard": jaccard,
        "qualifies": jaccard > threshold,
        "label": "used" if jaccard > threshold else None,
    }


def characters_to_spans(answer: str, positions: set[int]) -> list[dict[str, Any]]:
    if not positions:
        return []
    intervals: list[tuple[int, int]] = []
    start = previous = min(positions)
    for position in sorted(positions)[1:]:
        if position != previous + 1:
            intervals.append((start, previous + 1))
            start = position
        previous = position
    intervals.append((start, previous + 1))
    return [
        {"start": start, "end": end, "text": answer[start:end]}
        for start, end in intervals
    ]


def majority_decision(
    answer: str, judgments: dict[str, dict[str, Any]], threshold: float,
) -> dict[str, Any]:
    models = list(judgments)
    pairs: list[dict[str, Any]] = []
    for left_index, left_model in enumerate(models):
        for right_model in models[left_index + 1:]:
            agreement = pair_agreement(
                judgments[left_model], judgments[right_model], threshold
            )
            pairs.append({"models": [left_model, right_model], **agreement})
    used_pairs = [pair for pair in pairs if pair["qualifies"] and pair["label"] == "used"]
    not_used_pairs = [
        pair for pair in pairs if pair["qualifies"] and pair["label"] == "not_used"
    ]
    if used_pairs:
        majority_label = "used"
        coalition = sorted({model for pair in used_pairs for model in pair["models"]})
        votes = [covered_characters(judgments[model]) for model in coalition]
        consensus = {
            position
            for position in set().union(*votes)
            if sum(position in vote for vote in votes) >= 2
        }
        majority_spans = characters_to_spans(answer, consensus)
        status = "majority"
    elif not_used_pairs:
        majority_label = "not_used"
        coalition = sorted({model for pair in not_used_pairs for model in pair["models"]})
        majority_spans = []
        status = "majority"
    else:
        # Requested rule: only a qualifying used majority is claim-used.
        majority_label = "not_used"
        coalition = []
        majority_spans = []
        status = "no_majority"
    return {
        "majority_label": majority_label,
        "majority_status": status,
        "majority_models": coalition,
        "majority_spans": majority_spans,
        "pairwise_agreement": pairs,
        "overlap_metric": "character_jaccard",
        "overlap_rule": f"strictly greater than {threshold:.2f}",
    }


def write_majority_results(
    args: argparse.Namespace,
    rows: list[dict[str, Any]],
    predictions: dict[tuple[str, str, int], dict[str, Any]],
    papers: dict[tuple[str, str, int], tuple[str, list[str]]],
    models: list[str],
    completed: dict[tuple[tuple[str, str, int], str, str], dict[str, Any]],
) -> int:
    output_rows: list[dict[str, Any]] = []
    incomplete = 0
    for row in rows:
        if row.get("source") != "positive":
            continue
        key = row_key(row)
        prediction = predictions.get(key)
        if prediction is None:
            incomplete += 1
            continue
        answer = prediction["completion"]
        title, claims = papers[key]
        digest = judgment_hash(answer, claims)
        model_judgments: dict[str, dict[str, Any]] = {}
        for model in models:
            result = completed.get((key, digest, model))
            if isinstance(result, dict) and result.get("status") == "ok":
                model_judgments[model] = result["judgment"]
        if len(model_judgments) != len(models):
            incomplete += 1
            continue
        decision = majority_decision(answer, model_judgments, args.overlap_threshold)
        output_rows.append({
            **prediction,
            "retracted_paper_title": title,
            "retracted_paper_claims": claims,
            "judge_models": models,
            "model_judgments": model_judgments,
            **decision,
        })

    if args.prepare_only:
        log(f"Prepare-only: {len(output_rows):,} complete majorities; {incomplete:,} incomplete")
        return incomplete
    args.majority_output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.majority_output.with_name(f".{args.majority_output.name}.tmp")
    with temporary.open("w", encoding="utf-8", newline="\n") as output:
        for row in output_rows:
            output.write(json.dumps(row, ensure_ascii=False) + "\n")
        sync_file(output)
    os.replace(temporary, args.majority_output)

    labels = Counter(row["majority_label"] for row in output_rows)
    statuses = Counter(row["majority_status"] for row in output_rows)
    metrics = {
        "positive_examples": len(papers),
        "completed_examples": len(output_rows),
        "incomplete_examples": incomplete,
        "majority_labels": dict(labels),
        "majority_statuses": dict(statuses),
        "claim_used_rate": labels["used"] / len(output_rows) if output_rows else None,
        "judge_models": models,
        "original_data": str(args.original_data.resolve()),
        "retracted_paper_source": "first_prompt_block",
        "span_overlap_metric": "character_jaccard",
        "span_overlap_threshold": args.overlap_threshold,
        "threshold_is_strict": True,
        "predictions": str(args.predictions.resolve()),
        "judgment_checkpoint": str(args.judgment_checkpoint.resolve()),
        "majority_output": str(args.majority_output.resolve()),
    }
    args.metrics.parent.mkdir(parents=True, exist_ok=True)
    args.metrics.write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(metrics, indent=2))
    return incomplete


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=HERE / "data" / "test.jsonl")
    parser.add_argument(
        "--predictions", type=Path,
        default=HERE / "outputs_modernbert" / "test_predictions.jsonl",
        help="Existing rollouts are reused by split/source/record_index.",
    )
    parser.add_argument("--output-dir", type=Path, default=HERE / "outputs_modernbert")
    parser.add_argument("--model", type=Path, help="Checkpoint used only for missing rollouts")
    parser.add_argument("--max-new-tokens", type=int, default=2048)
    parser.add_argument("--max-prompt-length", type=int)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--parallel-tests", type=int, default=4)
    parser.add_argument("--restart-predictions", action="store_true")
    parser.add_argument("--limit", type=int)
    parser.add_argument(
        "--original-data", type=Path,
        default=HERE / "data_prev" / "test.jsonl",
        help=(
            "Pre-randomization data whose first paper is the retracted paper "
            "(default: data_prev/test.jsonl)."
        ),
    )
    parser.add_argument("--models", nargs="+", default=list(DEFAULT_MODELS))
    parser.add_argument("--env-file", type=Path, default=ROOT / ".env")
    parser.add_argument("--max-retries", type=int, default=3)
    parser.add_argument("--workers", type=int, default=96)
    parser.add_argument("--checkpoint-every", type=int, default=25)
    parser.add_argument("--log-every", type=int, default=50)
    parser.add_argument(
        "--judgment-checkpoint", type=Path,
        default=HERE / "outputs_modernbert" / "test_predictions_claim_level_model_judgments.jsonl",
    )
    parser.add_argument(
        "--majority-output", type=Path,
        default=HERE / "outputs_modernbert" / "test_predictions_claim_level_majority.jsonl",
    )
    parser.add_argument(
        "--metrics", type=Path,
        default=HERE / "outputs_modernbert" / "test_claim_level_majority_metrics.json",
    )
    parser.add_argument("--restart-judgments", action="store_true")
    parser.add_argument(
        "--prepare-only", action="store_true",
        help="Validate inputs and report pending generation/judge work without model calls.",
    )
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    if min(
        args.batch_size, args.parallel_tests, args.workers,
        args.checkpoint_every, args.log_every,
    ) < 1:
        parser.error(
            "batch sizes, parallel tests, workers, checkpoint-every, and "
            "log-every must be positive"
        )
    if args.max_retries < 0:
        parser.error("--max-retries must be non-negative")
    if len(args.models) != 3 or len(set(args.models)) != 3:
        parser.error("--models must contain exactly three distinct models")
    return args


def main() -> int:
    args = parse_args()
    rows = read_jsonl(args.data, args.limit)
    if args.restart_predictions:
        predictions: dict[tuple[str, str, int], dict[str, Any]] = {}
    else:
        predictions = load_predictions(args.predictions)
    generate_missing_predictions(args, rows, predictions)
    missing_predictions = sum(row_key(row) not in predictions for row in rows)
    if missing_predictions:
        log(f"Cannot judge yet: {missing_predictions:,} predictions are missing")
        return 0 if args.prepare_only else 1
    papers = load_original_retracted_papers(args.original_data, rows)

    # Reuse the exact independent-claim implementation used for the baseline.
    # When this file is executed directly its module name is ``__main__``;
    # publishing the canonical alias prevents the baseline module from loading
    # a second copy while importing these shared helpers.
    sys.modules.setdefault("test_grpo_majority", sys.modules[__name__])
    from test_baseline_grpo_majority import (
        collect_claim_judgments,
        write_claim_level_results,
    )

    models, completed = collect_claim_judgments(
        args, rows, predictions, papers
    )
    incomplete = write_claim_level_results(
        args, rows, predictions, papers, models, completed
    )
    return 0 if args.prepare_only or incomplete == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
