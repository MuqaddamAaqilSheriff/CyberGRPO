"""Try a trained policy on a fresh hidden synthetic environment."""
from __future__ import annotations

import argparse
import json
from .environment import make_episode, task_messages, TOOLS
from .rewards import run_plan


def generate_decision(model_path: str, adapter_path: str, episode, max_new_tokens: int = 120) -> str:
    import torch
    from peft import PeftModel
    from transformers import AutoTokenizer, AutoModelForCausalLM

    tok = AutoTokenizer.from_pretrained(adapter_path or model_path)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    base = AutoModelForCausalLM.from_pretrained(
        model_path, torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32
    )
    model = PeftModel.from_pretrained(base, adapter_path) if adapter_path else base
    model = model.to("cuda" if torch.cuda.is_available() else "cpu").eval()
    inputs = tok.apply_chat_template(
        task_messages(episode), add_generation_prompt=True,
        enable_thinking=False, return_tensors="pt"
    ).to(model.device)
    with torch.no_grad():
        result = model.generate(
            inputs, max_new_tokens=max_new_tokens, do_sample=False,
            eos_token_id=tok.eos_token_id, pad_token_id=tok.pad_token_id,
        )
    return tok.decode(result[0][inputs.shape[1]:], skip_special_tokens=True).strip()


def main() -> None:
    p = argparse.ArgumentParser(description="Inspect the trained policy on a never-seen synthetic scenario")
    p.add_argument("--model", default="Qwen/Qwen3-0.6B")
    p.add_argument("--adapter", default="outputs/cybergrpo/adapter")
    p.add_argument("--seed", type=int, default=98765)
    p.add_argument("--without-adapter", action="store_true")
    args = p.parse_args()
    ep = make_episode(args.seed)
    output = generate_decision(args.model, "" if args.without_adapter else args.adapter, ep)
    print("GOAL:", ep.task)
    print("AVAILABLE:", list(TOOLS))
    print("POLICY OUTPUT:", output)
    print(json.dumps(run_plan(ep, output), indent=2))


if __name__ == "__main__":
    main()
