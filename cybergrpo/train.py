"""Real gradient-based GRPO policy training via Hugging Face TRL (no prior SFT)."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from .environment import make_episode, format_prompt
from .rewards import RewardEngine, make_reward_functions


def train(args: argparse.Namespace, reward_engine: RewardEngine | None = None) -> None:
    # Imported lazily so the sandbox and unit tests need no GPU or ML packages.
    import torch
    from datasets import Dataset
    from peft import LoraConfig
    from transformers import AutoTokenizer, set_seed
    from trl import GRPOConfig, GRPOTrainer

    if not torch.cuda.is_available() and not args.allow_cpu:
        raise RuntimeError("GRPO training requires a CUDA GPU by default. Use --allow-cpu only for tiny experiments.")
    if args.group_size < 2:
        raise ValueError("GRPO needs at least 2 sampled completions per prompt")
    if args.num_tasks < args.group_size:
        raise ValueError("num_tasks must be >= group_size")
    set_seed(args.seed)
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    episodes = [make_episode(args.seed + i) for i in range(args.num_tasks)]
    samples = [{"prompt": format_prompt(ep, tokenizer), "episode": ep.to_json()} for ep in episodes]
    dataset = Dataset.from_list(samples)
    output_path = Path(args.output)
    output_path.mkdir(parents=True, exist_ok=True)

    bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    fp16 = torch.cuda.is_available() and not bf16
    model_dtype = "bfloat16" if bf16 else "float16" if fp16 else "float32"
    config = GRPOConfig(
        output_dir=str(output_path),
        max_steps=args.steps,
        per_device_train_batch_size=args.group_size,
        gradient_accumulation_steps=1,
        num_generations=args.group_size,
        learning_rate=args.lr,
        warmup_steps=min(3, max(0, args.steps // 10)),
        max_prompt_length=args.max_prompt_length,
        max_completion_length=args.max_completion_length,
        temperature=1.0,
        top_p=1.0,
        reward_weights=[0.5, 0.5],
        scale_rewards="group",
        beta=args.beta,
        epsilon=0.2,
        num_iterations=1,
        loss_type="grpo",  # actual clipped/group-relative GRPO surrogate
        model_init_kwargs={"torch_dtype": model_dtype},
        bf16=bf16,
        fp16=fp16,
        optim="adamw_torch",
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        max_grad_norm=1.0,
        disable_dropout=True,
        remove_unused_columns=False,
        logging_first_step=True,
        logging_steps=1,
        save_strategy="no",
        report_to="none",
        seed=args.seed,
        use_vllm=False,
    )
    lora = LoraConfig(
        r=8, lora_alpha=16, lora_dropout=0.0,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
        task_type="CAUSAL_LM", bias="none",
    )
    reward_fns = make_reward_functions(reward_engine or RewardEngine())
    trainer = GRPOTrainer(
        model=args.model,
        args=config,
        processing_class=tokenizer,
        peft_config=lora,
        reward_funcs=list(reward_fns),
        train_dataset=dataset,
    )
    print("Training a genuine GRPO policy; reference KL beta =", args.beta)
    print("Reward = 0.5 * tool-selection + 0.5 * sandbox completion")
    trainer.train()
    trainer.save_model(str(output_path / "adapter"))
    tokenizer.save_pretrained(str(output_path / "adapter"))
    (output_path / "run_config.json").write_text(json.dumps(vars(args), indent=2), encoding="utf-8")
    print("LoRA adapter saved to", output_path / "adapter")


def get_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Train a simulated cyber tool-selection LLM using GRPO + LoRA")
    p.add_argument("--model", default="Qwen/Qwen3-0.6B")
    p.add_argument("--output", default="outputs/cybergrpo")
    p.add_argument("--steps", type=int, default=20)
    p.add_argument("--num-tasks", type=int, default=160)
    p.add_argument("--group-size", type=int, default=4)
    p.add_argument("--max-prompt-length", type=int, default=1024)
    p.add_argument("--max-completion-length", type=int, default=120)
    p.add_argument("--lr", type=float, default=5e-5)
    p.add_argument("--beta", type=float, default=0.02, help="Reference-model KL coefficient. 0 disables it.")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--allow-cpu", action="store_true")
    return p


def main() -> None:
    args = get_parser().parse_args()
    train(args)


if __name__ == "__main__":
    main()
