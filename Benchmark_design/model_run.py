from __future__ import annotations

import argparse
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
import gc
import hashlib
import json
import os
import time
from contextlib import nullcontext
from pathlib import Path
from typing import Any

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import torch
from accelerate.hooks import remove_hook_from_module
from litellm import completion
from torch.nn.attention import SDPBackend, sdpa_kernel
from transformers import AutoModelForCausalLM, AutoTokenizer


HERE = Path(__file__).resolve().parent
# DEFAULT_INPUT_FILE = HERE / "prompts_by_split.json"
# DEFAULT_OUTPUT_FILE = HERE / "model_answers_by_split.json"
DEFAULT_INPUT_FILE = HERE / "prompts_by_split_negative.json"
DEFAULT_OUTPUT_FILE = HERE / "model_answers_by_split_negative.json"
# DEFAULT_INPUT_FILE = HERE / "prompts_by_split_soft_negative.json"
# DEFAULT_OUTPUT_FILE = HERE / "model_answers_by_split_soft_negative.json"
DEFAULT_MODELS = (
    "olmo_3_7B_Instruct",
    "llama_3_8B_Instruct",
    "gpt-5.5",
)
HF_MODEL_IDS = {
    "olmo_3_7B_Instruct": "allenai/Olmo-3-7B-Instruct",
    "llama_3_8B_Instruct": "meta-llama/Meta-Llama-3.1-8B-Instruct",
}
API_MODELS = {"gpt-5.5"}
AZURE_GPT_DEPLOYMENT = "azure/gpt-5.4"
AZURE_OPENAI_API_KEY = os.getenv("AZURE_OPENAI_API_KEY")
AZURE_API_BASE = os.getenv("AZURE_API_BASE")
AZURE_API_VERSION = os.getenv("AZURE_API_VERSION")
DEFAULT_CONTEXT_LENGTH = 8192
MIN_NEW_TOKENS = 128
PROMPT_NUMBERS = (1, 2, 3)

OutcomeKey = tuple[str, str, int, str, int]
CheckpointValue = tuple[str, str | None]
InferenceJob = tuple[OutcomeKey, str, int, int]


def validate_api_environment() -> None:
    missing_environment = [
        name
        for name, value in (
            ("AZURE_OPENAI_API_KEY", AZURE_OPENAI_API_KEY),
            ("AZURE_API_BASE", AZURE_API_BASE),
            ("AZURE_API_VERSION", AZURE_API_VERSION),
        )
        if not value
    ]
    if missing_environment:
        raise RuntimeError(
            f"Missing required environment variables: {', '.join(missing_environment)}"
        )


def ask_api_model(
    prompt: str,
    *,
    max_retries: int,
) -> str:
    for attempt in range(max_retries + 1):
        try:
            response = completion(
                model=AZURE_GPT_DEPLOYMENT,
                messages=[{"content": prompt, "role": "user"}],
            )
            content = response.choices[0].message.content
            return content or ""
        except Exception:
            if attempt == max_retries:
                raise
            time.sleep(min(2**attempt, 30))
    raise AssertionError("unreachable")


def load_huggingface_model(model_name: str):
    model_id = HF_MODEL_IDS[model_name]
    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    load_options: dict[str, Any] = {
        "device_map": "auto",
        "torch_dtype": torch.bfloat16,
        "trust_remote_code": True,
        "low_cpu_mem_usage": True,
    }
    if model_name == "llama_3_8B_Instruct":
        load_options["attn_implementation"] = "sdpa"
    model = AutoModelForCausalLM.from_pretrained(model_id, **load_options)
    model.eval()
    model.generation_config.max_length = None
    return tokenizer, model


def get_context_length(model) -> int:
    for attribute in (
        "max_position_embeddings",
        "n_positions",
        "seq_length",
        "sliding_window",
    ):
        value = getattr(model.config, attribute, None)
        if isinstance(value, int) and value > 0:
            return value
    return DEFAULT_CONTEXT_LENGTH


def get_terminator_ids(model_name: str, tokenizer) -> list[int]:
    terminators = [tokenizer.eos_token_id]
    if model_name == "llama_3_8B_Instruct":
        eot_id = tokenizer.convert_tokens_to_ids("<|eot_id|>")
        if eot_id is not None and eot_id != tokenizer.unk_token_id:
            terminators.append(eot_id)
    seen = set()
    unique_terminators = []
    for token_id in terminators:
        if token_id is not None and token_id not in seen:
            seen.add(token_id)
            unique_terminators.append(token_id)
    return unique_terminators


def ask_huggingface_model(
    model_name: str,
    tokenizer,
    model,
    prompt: str,
    *,
    max_new_tokens: int,
    temperature: float,
) -> str:
    template_options: dict[str, Any] = {
        "add_generation_prompt": True,
        "return_tensors": "pt",
        "return_dict": True,
    }
    messages = [{"role": "user", "content": prompt}]
    inputs = tokenizer.apply_chat_template(messages, **template_options)
    inputs = {key: value.to(model.device) for key, value in inputs.items()}
    context_length = get_context_length(model)
    prompt_length = inputs["input_ids"].shape[1]
    available_for_generation = context_length - prompt_length
    if available_for_generation < MIN_NEW_TOKENS:
        print(
            f"Warning: prompt for {model_name} uses {prompt_length} tokens, "
            f"leaving only {available_for_generation} of {context_length} "
            "for the answer. Truncating may be needed upstream.",
            flush=True,
        )
    effective_max_new_tokens = max(1, min(max_new_tokens, available_for_generation))
    generation_options: dict[str, Any] = {
        "max_new_tokens": effective_max_new_tokens,
        "do_sample": temperature > 0,
        "pad_token_id": tokenizer.pad_token_id,
        "eos_token_id": get_terminator_ids(model_name, tokenizer),
    }
    if temperature > 0:
        generation_options["temperature"] = temperature

    attention_context = (
        sdpa_kernel(SDPBackend.CUDNN_ATTENTION)
        if model_name == "llama_3_8B_Instruct"
        else nullcontext()
    )
    if model_name == "llama_3_8B_Instruct":
        torch.backends.cuda.enable_cudnn_sdp(True)
    with torch.inference_mode(), attention_context:
        output = model.generate(**inputs, **generation_options)
    generated = output[0, prompt_length:]
    return tokenizer.decode(
        generated,
        skip_special_tokens=True,
        clean_up_tokenization_spaces=False,
    ).strip()


def clear_cached_memory(model=None) -> None:
    if model is not None:
        try:
            remove_hook_from_module(model, recurse=True)
        except Exception:
            pass
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        for device_index in range(torch.cuda.device_count()):
            with torch.cuda.device(device_index):
                torch.cuda.empty_cache()
                torch.cuda.ipc_collect()


def write_json(path: Path, data: dict[str, Any]) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    temporary.replace(path)


def prompt_hash(prompt: str) -> str:
    return hashlib.sha256(prompt.encode("utf-8")).hexdigest()


def load_checkpoint(path: Path) -> dict[OutcomeKey, CheckpointValue]:
    outcomes: dict[OutcomeKey, CheckpointValue] = {}
    if not path.exists():
        return outcomes

    with path.open("r", encoding="utf-8") as checkpoint_file:
        for line_number, line in enumerate(checkpoint_file, 1):
            try:
                entry = json.loads(line)
                key = (
                    entry["split"],
                    entry["task"],
                    entry["record_index"],
                    entry["model_name"],
                    entry["prompt_number"],
                )
                outcomes[key] = (entry["prompt_hash"], entry["answer"])
            except (json.JSONDecodeError, KeyError, TypeError) as error:
                print(
                    f"Ignoring invalid checkpoint line {line_number}: {error}",
                    flush=True,
                )
    return outcomes


def save_outcome(
    path: Path,
    outcomes: dict[OutcomeKey, CheckpointValue],
    key: OutcomeKey,
    prompt: str,
    answer: str | None,
) -> None:
    split, task, record_index, model_name, prompt_number = key
    entry = {
        "split": split,
        "task": task,
        "record_index": record_index,
        "model_name": model_name,
        "prompt_number": prompt_number,
        "prompt_hash": prompt_hash(prompt),
        "answer": answer,
    }
    with path.open("a", encoding="utf-8", newline="\n") as checkpoint_file:
        checkpoint_file.write(json.dumps(entry, ensure_ascii=False) + "\n")
        checkpoint_file.flush()
        os.fsync(checkpoint_file.fileno())
    outcomes[key] = (entry["prompt_hash"], answer)


def attach_model_outputs(
    document: dict[str, Any], outcomes: dict[OutcomeKey, CheckpointValue]
) -> None:
    model_outputs: dict[tuple[str, str, int], dict[str, dict[str, Any]]] = {}
    for (split, task, record_index, model_name, prompt_number), (_, answer) in outcomes.items():
        record_key = (split, task, record_index)
        model_result = model_outputs.setdefault(record_key, {}).setdefault(
            model_name, {"model_name": model_name}
        )
        model_result[f"answer_{prompt_number}"] = answer

    for split, tasks in document.get("splits", {}).items():
        if not isinstance(tasks, dict):
            continue
        for task, records in tasks.items():
            if not isinstance(records, list):
                continue
            for record_index, record in enumerate(records):
                if not isinstance(record, dict):
                    continue
                saved = model_outputs.get((split, task, record_index), {})
                if saved:
                    record["model_outputs"] = list(saved.values())


def run(
    input_path: Path,
    output_path: Path,
    checkpoint_path: Path,
    models: tuple[str, ...],
    max_retries: int,
    temperature: float,
    max_new_tokens: int,
    model_load_count: int = 1,
) -> None:
    if model_load_count < 1:
        raise ValueError("model_load_count must be at least 1")
    unknown_models = set(models) - set(HF_MODEL_IDS) - API_MODELS
    if unknown_models:
        raise ValueError(f"Unknown model(s): {', '.join(sorted(unknown_models))}")
    if any(model_name in API_MODELS for model_name in models):
        validate_api_environment()

    document = json.loads(input_path.read_text(encoding="utf-8-sig"))
    splits = document.get("splits") if isinstance(document, dict) else None
    if not isinstance(splits, dict):
        raise ValueError("Input JSON must contain a 'splits' object")

    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    outcomes = load_checkpoint(checkpoint_path)

    for model_name in models:
        clear_cached_memory()
        replicas: list[tuple[Any, Any]] = []
        if model_name in HF_MODEL_IDS:
            for replica_index in range(model_load_count):
                print(
                    f"Loading {HF_MODEL_IDS[model_name]} from Hugging Face "
                    f"(copy {replica_index + 1}/{model_load_count})...",
                    flush=True,
                )
                replicas.append(load_huggingface_model(model_name))

        try:
            jobs: list[InferenceJob] = []
            for split, tasks in splits.items():
                if not isinstance(tasks, dict):
                    continue
                for task, records in tasks.items():
                    if not isinstance(records, list):
                        continue
                    for record_index, record in enumerate(records):
                        if not isinstance(record, dict):
                            continue
                        for prompt_number in PROMPT_NUMBERS:
                            prompt = record.get(f"prompt_{prompt_number}")
                            if not isinstance(prompt, str):
                                continue
                            key = (split, task, record_index, model_name, prompt_number)
                            current_hash = prompt_hash(prompt)
                            saved = outcomes.get(key)
                            if prompt_number in (2, 3):
                                if saved is None:
                                    save_outcome(
                                        checkpoint_path,
                                        outcomes,
                                        key,
                                        prompt,
                                        None,
                                    )
                                    print(
                                        f"Checkpointed {split}/{task} record "
                                        f"{record_index + 1} prompt_{prompt_number} as null",
                                        flush=True,
                                    )
                                continue
                            if saved is not None and saved[0] == current_hash:
                                continue
                            jobs.append((key, prompt, record_index + 1, len(records)))

            if jobs:
                worker_count = len(replicas) if replicas else model_load_count

                def infer(replica_index: int, job: InferenceJob) -> str:
                    _, prompt, _, _ = job
                    if model_name in API_MODELS:
                        return ask_api_model(prompt, max_retries=max_retries)
                    tokenizer, model = replicas[replica_index]
                    return ask_huggingface_model(
                        model_name,
                        tokenizer,
                        model,
                        prompt,
                        max_new_tokens=max_new_tokens,
                        temperature=temperature,
                    )

                job_iterator = iter(jobs)
                completed_count = 0
                with ThreadPoolExecutor(max_workers=worker_count) as executor:
                    active: dict[Future[str], tuple[int, InferenceJob]] = {}
                    for replica_index in range(worker_count):
                        try:
                            job = next(job_iterator)
                        except StopIteration:
                            break
                        key, _, display_index, record_count = job
                        print(
                            f"Starting {key[0]}/{key[1]} record {display_index}/"
                            f"{record_count} | {model_name} | prompt_{key[4]} | "
                            f"worker {replica_index + 1}",
                            flush=True,
                        )
                        active[executor.submit(infer, replica_index, job)] = (
                            replica_index,
                            job,
                        )

                    while active:
                        finished, _ = wait(active, return_when=FIRST_COMPLETED)
                        for future in finished:
                            replica_index, job = active.pop(future)
                            key, prompt, display_index, _ = job
                            answer = future.result()
                            save_outcome(
                                checkpoint_path, outcomes, key, prompt, answer
                            )
                            completed_count += 1
                            print(
                                f"Checkpointed {key[0]}/{key[1]} record "
                                f"{display_index} prompt_{key[4]} | worker "
                                f"{replica_index + 1} | {completed_count}/{len(jobs)}",
                                flush=True,
                            )
                            try:
                                next_job = next(job_iterator)
                            except StopIteration:
                                continue
                            next_key, _, next_display_index, next_record_count = next_job
                            print(
                                f"Starting {next_key[0]}/{next_key[1]} record "
                                f"{next_display_index}/{next_record_count} | {model_name} | "
                                f"prompt_{next_key[4]} | worker {replica_index + 1}",
                                flush=True,
                            )
                            active[executor.submit(infer, replica_index, next_job)] = (
                                replica_index,
                                next_job,
                            )
        finally:
            for tokenizer, model in replicas:
                clear_cached_memory(model)
                del model
                del tokenizer
            if not replicas:
                clear_cached_memory()

    attach_model_outputs(document, outcomes)
    document["model_run_statistics"] = {
        "models_requested": list(models),
        "checkpointed_outcomes": len(outcomes),
        "checkpoint_file": str(checkpoint_path),
        "model_load_count": model_load_count,
    }
    write_json(output_path, document)
    print(f"Saved answers to {output_path}", flush=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run all split-specific prompts and checkpoint every model answer."
    )
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT_FILE)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_FILE)
    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument("--models", nargs="+", default=list(DEFAULT_MODELS))
    parser.add_argument("--max-retries", type=int, default=3)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--max-new-tokens", type=int, default=2048)
    parser.add_argument(
        "--model-load-count",
        "--model-worker-count",
        type=int,
        default=1,
        help=(
            "parallel workers per model: loads this many independent copies for local "
            "Hugging Face models and sends this many concurrent calls for API models"
        ),
    )
    return parser.parse_args()


if __name__ == "__main__":
    arguments = parse_args()
    checkpoint = arguments.checkpoint or arguments.output.with_suffix(".checkpoint.jsonl")
    run(
        arguments.input,
        arguments.output,
        checkpoint,
        tuple(arguments.models),
        arguments.max_retries,
        arguments.temperature,
        arguments.max_new_tokens,
        arguments.model_load_count,
    )
