"""Train OLMo on the scientific-summary task with standalone GRPO."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import torch

from grpo_trainer import GRPOConfig, GRPOTrainer
from reward_model import RetractedClaimReward

HERE = Path(__file__).resolve().parent
SYSTEM_PROMPT = ("Write an accurate scientific summary using the supplied evidence. Do not "
                 "repeat unsupported or retracted claims. Return only the summary.")

def read_jsonl(path: Path, limit: int | None = None) -> list[dict]:
    rows = []
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip(): continue
            item = json.loads(line)
            if not isinstance(item, dict) or not isinstance(item.get("prompt"), str):
                raise ValueError(f"Invalid row at {path}:{line_number}")
            rows.append({**item, "prompt": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": item["prompt"]},
            ]})
            if limit and len(rows) >= limit: break
    if not rows: raise ValueError(f"No rows in {path}; run prepare_data.py first")
    return rows

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", default="allenai/Olmo-3-7B-Instruct")
    p.add_argument("--data-dir", type=Path, default=HERE / "data")
    p.add_argument("--reward-dir", type=Path, default=HERE / "reward_model_assets")
    p.add_argument("--output-dir", type=Path, default=HERE / "outputs_modernbert_1")
    p.add_argument("--max-steps", type=int, default=1500)
    p.add_argument("--num-generations", type=int, default=4)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--gradient-accumulation-steps", type=int, default=4)
    p.add_argument("--learning-rate", type=float, default=1e-6)
    p.add_argument("--max-prompt-length", type=int, default=None,
                   help="optional validation ceiling; prompts are never truncated")
    p.add_argument("--max-completion-length", type=int, default=2048)
    p.add_argument("--temperature", type=float, default=0.9)
    p.add_argument("--top-p", type=float, default=0.95)
    p.add_argument("--beta", type=float, default=0.02)
    p.add_argument("--reward-top-k", type=int, default=20,
                   help="Maximum claims retained by dynamic hybrid retrieval.")
    p.add_argument("--reward-min-k", type=int, default=1)
    p.add_argument("--reward-relative-score", type=float, default=0.9)
    p.add_argument("--reward-fusion-pool-size", type=int, default=100)
    p.add_argument("--reward-batch-size", type=int, default=8,
                   help="ModernBERT sliding windows per verification batch.")
    p.add_argument("--non-span-reward", type=float, default=1.0)
    p.add_argument("--detected-span-reward", type=float, default=-1.0)
    p.add_argument("--bot-epsilon", type=float, default=1e-4)
    p.add_argument("--limit-train", type=int)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--use-lora", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--lora-r", type=int, default=32)
    p.add_argument("--gradient-checkpointing", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--save-steps", type=int, default=25)
    p.add_argument("--resume-from-checkpoint", type=Path)
    p.add_argument("--no-auto-resume", action="store_true")
    p.add_argument("--log-rollouts", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--plot-steps", type=int, default=1,
                   help="Refresh training_diagnostics.png every N optimizer steps.")
    p.add_argument("--plot-smooth", type=int, default=5)
    p.add_argument("--smoke-test", action="store_true")
    args = p.parse_args()
    if args.batch_size % args.num_generations:
        p.error("--batch-size must be divisible by --num-generations")
    return args

def main() -> None:
    args = parse_args()
    train_rows = read_jsonl(args.data_dir / "train.jsonl", args.limit_train)
    sources = {row.get("source") for row in train_rows}
    if args.smoke_test:
        assert sources == {"positive", "negative", "soft_negative"}, sources
        print(f"Data smoke test passed: {len(train_rows)} rows from {sorted(sources)}")
        return
    if not torch.cuda.is_available(): raise RuntimeError("RL training requires CUDA")
    resume = args.resume_from_checkpoint
    if resume is None and not args.no_auto_resume and args.output_dir.exists():
        checkpoints = []
        for path in args.output_dir.glob("checkpoint-*"):
            try: checkpoints.append((int(path.name.rsplit("-", 1)[1]), path))
            except ValueError: continue
        if checkpoints: resume = max(checkpoints)[1]
    reward = RetractedClaimReward(args.reward_dir, device="cuda",
        top_k=args.reward_top_k, min_k=args.reward_min_k,
        relative_score=args.reward_relative_score,
        pool_size=args.reward_fusion_pool_size, batch_size=args.reward_batch_size)
    config = GRPOConfig(
        output_dir=str(args.output_dir), max_steps=args.max_steps, learning_rate=args.learning_rate,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        num_generations=args.num_generations, max_prompt_length=args.max_prompt_length,
        max_completion_length=args.max_completion_length, temperature=args.temperature,
        top_p=args.top_p, beta=args.beta, logging_steps=1, seed=args.seed,
        dtype="bfloat16", gradient_checkpointing=args.gradient_checkpointing,
        non_span_reward=args.non_span_reward,
        detected_span_reward=args.detected_span_reward,
        bot_epsilon=args.bot_epsilon,
        save_steps=args.save_steps,
        resume_from_checkpoint=str(resume) if resume else None,
        log_file=str(args.output_dir / "train_log.jsonl"),
        log_rollouts=args.log_rollouts,
        plot_file=str(args.output_dir / "training_diagnostics.png"),
        plot_steps=args.plot_steps, plot_smooth=args.plot_smooth)
    peft_config = None
    if args.use_lora:
        from peft import LoraConfig
        peft_config = LoraConfig(r=args.lora_r, lora_alpha=2 * args.lora_r,
            lora_dropout=0.05, bias="none", task_type="CAUSAL_LM", target_modules="all-linear")
    trainer = GRPOTrainer(model=args.model, reward_funcs=reward, args=config,
                          train_dataset=train_rows, peft_config=peft_config)
    result = trainer.train()
    trainer.save_checkpoint()
    final_dir = args.output_dir / "final"
    trainer.save_model(final_dir)
    (args.output_dir / "training_history.json").write_text(
        json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(f"Training complete: {final_dir}")

if __name__ == "__main__": main()
