"""Compact standalone GRPO trainer with no dependency on TRL.

The implementation follows the core algorithm used by TRL's GRPOTrainer for
single-process causal-language-model training. It intentionally omits distributed,
vLLM, DeepSpeed, multimodal, and remote reward-model integrations.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
import math
from pathlib import Path
import random
from typing import Any, Callable, Sequence

import torch
from torch import Tensor
from transformers import AutoModelForCausalLM, AutoTokenizer


RewardFunction = Callable[..., list[Any]]


@dataclass
class GRPOConfig:
    output_dir: str = "grpo_output"
    max_steps: int = 10
    learning_rate: float = 1e-6
    weight_decay: float = 0.0
    per_device_train_batch_size: int = 2
    gradient_accumulation_steps: int = 1
    num_generations: int = 2
    max_prompt_length: int | None = None
    max_completion_length: int = 128
    temperature: float = 1.0
    top_p: float = 1.0
    top_k: int = 0
    epsilon: float = 0.2
    beta: float = 0.0
    num_iterations: int = 1
    reward_weights: list[float] | None = None
    scale_rewards: bool = True
    max_grad_norm: float = 1.0
    logging_steps: int = 1
    seed: int = 42
    dtype: str = "bfloat16"
    device: str | None = None
    model_init_kwargs: dict[str, Any] = field(default_factory=dict)
    gradient_checkpointing: bool = True
    non_span_reward: float = 1.0
    detected_span_reward: float = -1.0
    bot_epsilon: float = 1e-4
    save_steps: int = 5
    resume_from_checkpoint: str | None = None
    log_file: str | None = None
    log_rollouts: bool = True
    plot_file: str | None = None
    plot_steps: int = 1
    plot_smooth: int = 5

    def __post_init__(self) -> None:
        integer_fields = (
            self.max_steps,
            self.per_device_train_batch_size,
            self.gradient_accumulation_steps,
            self.num_generations,
            self.max_completion_length,
            self.num_iterations,
            self.logging_steps,
            self.save_steps,
            self.plot_steps,
            self.plot_smooth,
        )
        if any(value < 1 for value in integer_fields):
            raise ValueError("step, batch, generation, length, iteration, and logging values must be positive")
        if self.per_device_train_batch_size % self.num_generations:
            raise ValueError(
                "per_device_train_batch_size must be divisible by num_generations"
            )
        if self.temperature <= 0:
            raise ValueError("temperature must be positive")
        if not 0 < self.top_p <= 1:
            raise ValueError("top_p must be in (0, 1]")
        if self.top_k < 0 or self.beta < 0 or self.epsilon < 0:
            raise ValueError("top_k, beta, and epsilon must be non-negative")
        if self.bot_epsilon <= 0:
            raise ValueError("bot_epsilon must be positive")
        if self.max_prompt_length is not None and self.max_prompt_length < 1:
            raise ValueError("max_prompt_length must be positive when supplied")


class GRPOTrainer:
    """Single-process Group Relative Policy Optimization trainer."""

    def __init__(
        self,
        model: str | torch.nn.Module,
        reward_funcs: RewardFunction | Sequence[RewardFunction],
        args: GRPOConfig,
        train_dataset: Sequence[dict[str, Any]],
        processing_class: Any | None = None,
        peft_config: Any | None = None,
    ) -> None:
        self.args = args
        self.reward_funcs = list(reward_funcs) if isinstance(reward_funcs, Sequence) else [reward_funcs]
        if not self.reward_funcs:
            raise ValueError("at least one reward function is required")
        self.reward_weights = args.reward_weights or [1.0] * len(self.reward_funcs)
        if len(self.reward_weights) != len(self.reward_funcs):
            raise ValueError("reward_weights must match reward_funcs")
        self.train_dataset = train_dataset
        if len(train_dataset) == 0:
            raise ValueError("train_dataset cannot be empty")

        self.device = torch.device(
            args.device or ("cuda" if torch.cuda.is_available() else "cpu")
        )
        self.dtype = self._resolve_dtype(args.dtype)
        model_id = model if isinstance(model, str) else getattr(model.config, "_name_or_path", "")
        self.tokenizer = processing_class or AutoTokenizer.from_pretrained(model_id)
        self.tokenizer.padding_side = "left"
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        if isinstance(model, str):
            init_kwargs = dict(args.model_init_kwargs)
            init_kwargs.setdefault("dtype", self.dtype)
            self.model = AutoModelForCausalLM.from_pretrained(model, **init_kwargs)
        else:
            self.model = model
        if peft_config is not None:
            try:
                from peft import get_peft_model
            except ImportError as error:
                raise ImportError("peft is required when peft_config is supplied") from error
            self.model = get_peft_model(self.model, peft_config)
        if args.gradient_checkpointing:
            self.model.gradient_checkpointing_enable()
            self.model.config.use_cache = False
        self.model.to(self.device)

        self.reference_model = None
        if args.beta > 0:
            if not isinstance(model, str):
                raise ValueError("beta > 0 currently requires model to be a model ID or path")
            init_kwargs = dict(args.model_init_kwargs)
            init_kwargs.setdefault("dtype", self.dtype)
            self.reference_model = AutoModelForCausalLM.from_pretrained(model, **init_kwargs)
            self.reference_model.to(self.device).eval()
            for parameter in self.reference_model.parameters():
                parameter.requires_grad_(False)

        trainable = [parameter for parameter in self.model.parameters() if parameter.requires_grad]
        self.optimizer = torch.optim.AdamW(
            trainable, lr=args.learning_rate, weight_decay=args.weight_decay
        )
        self.global_step = 0
        random.seed(args.seed)
        torch.manual_seed(args.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(args.seed)
        self.output_dir = Path(args.output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.log_file = Path(args.log_file) if args.log_file else self.output_dir / "train_log.jsonl"
        self.plot_file = Path(args.plot_file) if args.plot_file else None
        if args.resume_from_checkpoint:
            self.load_checkpoint(args.resume_from_checkpoint)

    @staticmethod
    def _resolve_dtype(name: str) -> torch.dtype:
        mapping = {
            "float32": torch.float32,
            "float16": torch.float16,
            "bfloat16": torch.bfloat16,
        }
        if name not in mapping:
            raise ValueError(f"unsupported dtype {name!r}; choose from {sorted(mapping)}")
        if name == "bfloat16" and not (
            torch.cuda.is_available() and torch.cuda.is_bf16_supported()
        ):
            return torch.float32
        return mapping[name]

    def _format_prompt(self, prompt: Any) -> str:
        if isinstance(prompt, str):
            return prompt
        if isinstance(prompt, list):
            return self.tokenizer.apply_chat_template(
                prompt, tokenize=False, add_generation_prompt=True
            )
        raise TypeError("each dataset row must contain a string or conversational 'prompt'")

    def _sample_rows(self, count: int) -> list[dict[str, Any]]:
        return [self.train_dataset[random.randrange(len(self.train_dataset))] for _ in range(count)]

    def _generate_group(self, rows: list[dict[str, Any]]) -> dict[str, Any]:
        group_size = self.args.num_generations
        prompt_texts = [self._format_prompt(row["prompt"]) for row in rows]
        expanded_prompts = [text for text in prompt_texts for _ in range(group_size)]
        encoded = self.tokenizer(
            expanded_prompts,
            return_tensors="pt",
            padding=True,
            truncation=False,
        ).to(self.device)
        prompt_width = encoded["input_ids"].shape[1]
        prompt_lengths = encoded["attention_mask"].sum(1)
        longest_prompt = int(prompt_lengths.max().item())
        if (self.args.max_prompt_length is not None
                and longest_prompt > self.args.max_prompt_length):
            raise ValueError(
                f"Full prompt has {longest_prompt} tokens, exceeding the configured "
                f"validation ceiling of {self.args.max_prompt_length}; no text was truncated. "
                "Raise or omit --max-prompt-length."
            )
        context_limit = self._context_limit()
        required = longest_prompt + self.args.max_completion_length
        if context_limit is not None and required > context_limit:
            raise ValueError(
                f"Full prompt ({longest_prompt}) + requested completion "
                f"({self.args.max_completion_length}) = {required} tokens, but the model "
                f"context window is {context_limit}. No prompt truncation is permitted."
            )

        self.model.eval()
        with torch.no_grad():
            sequences = self.model.generate(
                **encoded,
                do_sample=True,
                temperature=self.args.temperature,
                top_p=self.args.top_p,
                top_k=self.args.top_k,
                max_new_tokens=self.args.max_completion_length,
                pad_token_id=self.tokenizer.pad_token_id,
                eos_token_id=self.tokenizer.eos_token_id,
            )
        completion_ids = sequences[:, prompt_width:]
        completion_mask = self._completion_mask(completion_ids)
        attention_mask = torch.cat([encoded["attention_mask"], completion_mask], dim=1)
        completion_texts = self.tokenizer.batch_decode(completion_ids, skip_special_tokens=True)
        completions = [[{"role": "assistant", "content": text}] for text in completion_texts]

        with torch.no_grad():
            old_logps = self._completion_logps(self.model, sequences, attention_mask, prompt_width)
            ref_logps = (
                self._completion_logps(
                    self.reference_model, sequences, attention_mask, prompt_width
                )
                if self.reference_model is not None
                else None
            )

        repeated_columns = {
            key: [row.get(key) for row in rows for _ in range(group_size)]
            for key in rows[0]
            if key != "prompt"
        }
        rewards_by_func = []
        for reward_func in self.reward_funcs:
            values = reward_func(
                prompts=expanded_prompts,
                completions=completions,
                **repeated_columns,
            )
            if len(values) != len(completions):
                raise ValueError("reward function returned the wrong number of rewards")
            rewards_by_func.append(values)

        rewards = torch.zeros(len(completions), device=self.device, dtype=torch.float32)
        local_rewards = torch.zeros_like(completion_mask, dtype=torch.float32)
        has_local_rewards = False
        for weight, values in zip(self.reward_weights, rewards_by_func, strict=True):
            scalar_values = [getattr(value, "score", value) for value in values]
            tensor_values = torch.tensor(
                [0.0 if value is None else float(value) for value in scalar_values],
                device=self.device,
            )
            rewards += weight * tensor_values
            if any(hasattr(value, "spans") for value in values if value is not None):
                has_local_rewards = True
                for row, (text, value) in enumerate(zip(completion_texts, values)):
                    spans = tuple(getattr(value, "spans", ())) if value is not None else ()
                    localized = self._localized_token_rewards(text, spans, completion_mask.shape[1])
                    local_rewards[row] += weight * localized.to(self.device)
        grouped = rewards.view(len(rows), group_size)
        if self.args.scale_rewards:
            advantages = (grouped - grouped.mean(dim=1, keepdim=True)) / (
                grouped.std(dim=1, keepdim=True, unbiased=False) + 1e-4
            )
        else:
            advantages = grouped - grouped.mean(dim=1, keepdim=True)

        if has_local_rewards:
            # The span-derived process signal is the optimization reward. The
            # reward model's scalar score is retained only for diagnostics.
            token_rewards = local_rewards
            token_rewards = self._bag_of_tokens_advantages(
                token_rewards, completion_mask, len(rows), group_size
            )
        else:
            token_rewards = advantages.flatten().unsqueeze(1).expand_as(completion_mask).float()

        return {
            "sequences": sequences,
            "attention_mask": attention_mask,
            "completion_mask": completion_mask,
            "prompt_width": prompt_width,
            "old_logps": old_logps,
            "ref_logps": ref_logps,
            "advantages": advantages.flatten().detach(),
            "token_rewards": token_rewards.detach(),
            "rewards": rewards.detach(),
            "completion_texts": completion_texts,
            "prompt_texts": prompt_texts,
            "rows": rows,
            "reward_details": self._serialize_reward_details(
                completion_texts, rewards_by_func, rewards, token_rewards, completion_mask
            ),
        }

    def _context_limit(self) -> int | None:
        candidates = []
        for name in ("max_position_embeddings", "max_sequence_length", "n_positions"):
            value = getattr(self.model.config, name, None)
            if isinstance(value, int) and 0 < value < 10**9:
                candidates.append(value)
        tokenizer_limit = getattr(self.tokenizer, "model_max_length", None)
        if isinstance(tokenizer_limit, int) and 0 < tokenizer_limit < 10**9:
            candidates.append(tokenizer_limit)
        return min(candidates) if candidates else None

    def _serialize_reward_details(
        self, completion_texts: list[str], rewards_by_func: list[list[Any]],
        rewards: Tensor, token_rewards: Tensor, completion_mask: Tensor,
    ) -> list[dict[str, Any]]:
        details = []
        function_names = [getattr(func, "__name__", func.__class__.__name__)
                          for func in self.reward_funcs]
        for index, completion in enumerate(completion_texts):
            per_function = []
            all_spans: set[tuple[int, int]] = set()
            for name, values in zip(function_names, rewards_by_func):
                value = values[index]
                spans = [tuple(map(int, span)) for span in getattr(value, "spans", ())]
                all_spans.update(spans)
                per_function.append({
                    "name": name,
                    "score": None if value is None else float(getattr(value, "score", value)),
                    "spans": [
                        {"start": start, "end": end, "text": completion[start:end]}
                        for start, end in spans
                    ],
                })
            valid = token_rewards[index][completion_mask[index].bool()]
            details.append({
                "completion": completion,
                "total_scalar_reward": float(rewards[index].cpu()),
                "reward_functions": per_function,
                "detected_spans": [
                    {"start": start, "end": end, "text": completion[start:end]}
                    for start, end in sorted(all_spans)
                ],
                "completion_tokens": int(valid.numel()),
                "positive_reward_tokens": int((valid > 0).sum().item()),
                "negative_reward_tokens": int((valid < 0).sum().item()),
                "zero_reward_tokens": int((valid == 0).sum().item()),
                "token_rewards": valid.cpu().tolist(),
            })
        return details

    def _log_rollout(self, rollout: dict[str, Any], target_step: int) -> None:
        groups = []
        group_size = self.args.num_generations
        for row_index, (row, prompt) in enumerate(zip(rollout["rows"], rollout["prompt_texts"])):
            start = row_index * group_size
            groups.append({
                "dataset_row": row,
                "formatted_prompt": prompt,
                "rollouts": rollout["reward_details"][start:start + group_size],
            })
        event = {
            "event": "rollout",
            "optimizer_step_target": target_step,
            "groups": groups,
        }
        with self.log_file.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(event, ensure_ascii=False) + "\n")
            handle.flush()

    def _localized_token_rewards(
        self, text: str, spans: Sequence[tuple[int, int]], width: int
    ) -> Tensor:
        """Map reward-model character spans onto policy completion tokens."""
        encoded = self.tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
        offsets = encoded.get("offset_mapping", [])
        values = torch.full((width,), self.args.non_span_reward, dtype=torch.float32)
        for index, (start, end) in enumerate(offsets[:width]):
            if any(int(start) < span_end and int(end) > span_start for span_start, span_end in spans):
                values[index] = self.args.detected_span_reward
        return values

    def _bag_of_tokens_advantages(
        self,
        token_rewards: Tensor,
        completion_mask: Tensor,
        prompt_count: int,
        group_size: int,
    ) -> Tensor:
        """Compute the length-invariant BoT-GRPO advantages from equations (2)-(3).

        Each valid token has statistical weight ``1 / L_k``.  The outer ``1 / K``
        makes every rollout contribute one equally weighted observation regardless of
        its generated length. Padding never participates in the statistics or loss.
        """
        rewards = token_rewards.view(prompt_count, group_size, -1)
        mask = completion_mask.view(prompt_count, group_size, -1).bool()
        lengths = mask.sum(dim=-1).clamp_min(1).to(rewards.dtype)
        token_weights = mask.to(rewards.dtype) / lengths.unsqueeze(-1)

        means = (rewards * token_weights).sum(dim=(1, 2)) / group_size
        centered = rewards - means[:, None, None]
        variances = (centered.square() * token_weights).sum(dim=(1, 2)) / group_size
        scales = variances.sqrt() + self.args.bot_epsilon
        result = centered / scales[:, None, None]
        return (result * mask).view_as(token_rewards)

    def _completion_mask(self, completion_ids: Tensor) -> Tensor:
        mask = torch.ones_like(completion_ids, dtype=torch.long)
        eos_id = self.tokenizer.eos_token_id
        if eos_id is None:
            return mask
        is_eos = completion_ids.eq(eos_id)
        for row in range(completion_ids.shape[0]):
            positions = torch.nonzero(is_eos[row], as_tuple=False)
            if len(positions):
                mask[row, int(positions[0].item()) + 1 :] = 0
        return mask

    @staticmethod
    def _completion_logps(
        model: torch.nn.Module,
        sequences: Tensor,
        attention_mask: Tensor,
        prompt_width: int,
    ) -> Tensor:
        output = model(input_ids=sequences, attention_mask=attention_mask)
        logits = output.logits[:, :-1, :]
        next_tokens = sequences[:, 1:]
        token_logps = torch.log_softmax(logits, dim=-1).gather(
            dim=-1, index=next_tokens.unsqueeze(-1)
        ).squeeze(-1)
        return token_logps[:, prompt_width - 1 :]

    def _loss(self, rollout: dict[str, Any]) -> tuple[Tensor, dict[str, float]]:
        new_logps = self._completion_logps(
            self.model,
            rollout["sequences"],
            rollout["attention_mask"],
            rollout["prompt_width"],
        )
        old_logps = rollout["old_logps"]
        advantages = rollout["token_rewards"]
        ratio = torch.exp(new_logps - old_logps)
        unclipped = ratio * advantages
        clipped = torch.clamp(
            ratio, 1 - self.args.epsilon, 1 + self.args.epsilon
        ) * advantages
        per_token_loss = -torch.minimum(unclipped, clipped)

        mean_kl = torch.tensor(0.0, device=self.device)
        if rollout["ref_logps"] is not None:
            log_ratio = rollout["ref_logps"] - new_logps
            per_token_kl = torch.exp(log_ratio) - log_ratio - 1
            per_token_loss = per_token_loss + self.args.beta * per_token_kl
            mean_kl = self._masked_mean(per_token_kl, rollout["completion_mask"])

        loss = self._masked_mean(per_token_loss, rollout["completion_mask"])
        clipped_fraction = self._masked_mean(
            (torch.abs(ratio - 1) > self.args.epsilon).float(),
            rollout["completion_mask"],
        )
        metrics = {
            "loss": float(loss.detach()),
            "reward": float(rollout["rewards"].mean()),
            "reward_std": float(rollout["rewards"].std(unbiased=False)),
            "kl": float(mean_kl.detach()),
            "clip_fraction": float(clipped_fraction.detach()),
            "completion_length": float(rollout["completion_mask"].sum(1).float().mean()),
            "negative_token_fraction": float(
                self._masked_mean((rollout["token_rewards"] < 0).float(), rollout["completion_mask"])
            ),
        }
        return loss, metrics

    @staticmethod
    def _masked_mean(values: Tensor, mask: Tensor) -> Tensor:
        return (values * mask).sum() / mask.sum().clamp_min(1)

    def train(self) -> dict[str, Any]:
        prompts_per_microbatch = (
            self.args.per_device_train_batch_size // self.args.num_generations
        )
        history = []
        self.model.train()
        while self.global_step < self.args.max_steps:
            rollouts = [
                self._generate_group(self._sample_rows(prompts_per_microbatch))
                for _ in range(self.args.gradient_accumulation_steps)
            ]
            if self.args.log_rollouts:
                for rollout in rollouts:
                    self._log_rollout(rollout, self.global_step + 1)
            for _ in range(self.args.num_iterations):
                if self.global_step >= self.args.max_steps:
                    break
                step_metrics = []
                self.optimizer.zero_grad(set_to_none=True)
                for rollout in rollouts:
                    self.model.train()
                    loss, metrics = self._loss(rollout)
                    (loss / self.args.gradient_accumulation_steps).backward()
                    step_metrics.append(metrics)
                torch.nn.utils.clip_grad_norm_(
                    (p for p in self.model.parameters() if p.requires_grad),
                    self.args.max_grad_norm,
                )
                self.optimizer.step()
                self.global_step += 1
                aggregate = {
                    key: sum(item[key] for item in step_metrics) / len(step_metrics)
                    for key in step_metrics[0]
                }
                aggregate["step"] = self.global_step
                history.append(aggregate)
                if self.global_step % self.args.logging_steps == 0:
                    printable = " | ".join(
                        f"{key}={value:.4f}"
                        for key, value in aggregate.items()
                        if key != "step"
                    )
                    print(
                        f"step {self.global_step}/{self.args.max_steps} | {printable}",
                        flush=True,
                    )
                    with self.log_file.open("a", encoding="utf-8") as handle:
                        handle.write(json.dumps({"event": "metrics", **aggregate}, ensure_ascii=False) + "\n")
                        handle.flush()
                    if (self.plot_file is not None
                            and self.global_step % self.args.plot_steps == 0):
                        from plot_training_log import render_training_log
                        render_training_log(
                            self.log_file, self.plot_file, self.args.plot_smooth,
                            announce=False,
                        )
                if self.global_step % self.args.save_steps == 0:
                    self.save_checkpoint()
        return {"global_step": self.global_step, "history": history}

    def save_checkpoint(self, destination: str | Path | None = None) -> Path:
        """Save enough state to continue at the next optimization step."""
        checkpoint_dir = Path(destination or self.output_dir / f"checkpoint-{self.global_step}")
        checkpoint_dir.mkdir(parents=True, exist_ok=True)
        trainable = {
            name: parameter.detach().cpu()
            for name, parameter in self.model.named_parameters()
            if parameter.requires_grad
        }
        torch.save(trainable, checkpoint_dir / "trainable_model.pt")
        torch.save(self.optimizer.state_dict(), checkpoint_dir / "optimizer.pt")
        state = {
            "global_step": self.global_step,
            "python_rng_state": random.getstate(),
            "torch_rng_state": torch.get_rng_state(),
            "cuda_rng_state": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
        }
        torch.save(state, checkpoint_dir / "trainer_state.pt")
        (checkpoint_dir / "grpo_config.json").write_text(
            json.dumps(asdict(self.args), indent=2) + "\n", encoding="utf-8"
        )
        return checkpoint_dir

    def load_checkpoint(self, checkpoint: str | Path) -> None:
        checkpoint_dir = Path(checkpoint)
        if not checkpoint_dir.is_dir():
            raise FileNotFoundError(f"Checkpoint directory not found: {checkpoint_dir}")
        trainable = torch.load(checkpoint_dir / "trainable_model.pt", map_location="cpu", weights_only=True)
        parameters = dict(self.model.named_parameters())
        missing = [name for name in trainable if name not in parameters]
        if missing:
            raise ValueError(f"Checkpoint parameters do not match model: {missing[:3]}")
        with torch.no_grad():
            for name, value in trainable.items():
                parameters[name].copy_(value.to(parameters[name].device, parameters[name].dtype))
        self.optimizer.load_state_dict(torch.load(
            checkpoint_dir / "optimizer.pt", map_location=self.device, weights_only=True
        ))
        state = torch.load(checkpoint_dir / "trainer_state.pt", map_location="cpu", weights_only=False)
        self.global_step = int(state["global_step"])
        random.setstate(state["python_rng_state"])
        torch.set_rng_state(state["torch_rng_state"])
        if torch.cuda.is_available() and state.get("cuda_rng_state") is not None:
            torch.cuda.set_rng_state_all(state["cuda_rng_state"])
        print(f"Resumed from {checkpoint_dir} at step {self.global_step}", flush=True)

    def save_model(self, output_dir: str | Path | None = None) -> None:
        destination = Path(output_dir or self.args.output_dir)
        destination.mkdir(parents=True, exist_ok=True)
        self.model.save_pretrained(destination)
        self.tokenizer.save_pretrained(destination)
        (destination / "grpo_config.json").write_text(
            json.dumps(asdict(self.args), indent=2), encoding="utf-8"
        )
