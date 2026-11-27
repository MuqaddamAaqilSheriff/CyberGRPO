# CyberGRPO V2
Minimal simulated capability-selection experiment. Three hosts, three tools, two tasks. No real network operations.

## Tools and tasks
- `discover_hosts`: find active hosts.
- `scan_ports`: find ports after discovery.
- `detect_services`: identify services after scanning; deliberately unnecessary for both tasks.

Tasks: find all active hosts; find all active hosts with port 22 open. Host activity and service assignment vary with the seed. All three tools are always available. The policy sees task and descriptions, not host state. It outputs a JSON list in execution order.

## Rewards
R1 = 1 for the exact efficient reference plan, 0.5 for a valid list containing at least one relevant tool but not the exact plan, 0 otherwise. These two reference rules are only a toy proxy, not the eventual ground-truth-free judge. R2 = 1 if the sandbox independently verifies completion, otherwise 0. Total = 0.5 R1 + 0.5 R2. Invalid outputs receive zero. Extra tools can still complete the task but reduce R1. Missing-capability detection is deferred.

## Run locally (no GPU or model needed)
```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install pytest
python -m pytest -q
python -m examples.sandbox_demo
python -m examples.caf_adapter_example
```
## Train (CUDA GPU recommended)
Install a CUDA-compatible PyTorch, then:
```bash
python -m pip install -r requirements.txt
python -m cybergrpo.infer --without-adapter --seed 98765
python -m cybergrpo.train --steps 5 --num-tasks 64 --group-size 4
python -m cybergrpo.infer --adapter outputs/cybergrpo/adapter --seed 98765
```
Training retains the original Qwen3-0.6B, LoRA, TRL GRPO loss and equal reward weighting. Five steps are a smoke test, not evidence of improvement. Compare on multiple held-out seeds for evaluation. GPU training is not validated here.

## Files
`environment.py`: tasks, tools, sandbox, prompts. `rewards.py`: scoring and TRL callbacks. `train.py`: GRPO. `infer.py`: test one task. `adapters.py`: optional callbacks for future judge/sandbox integration; pass a custom RewardEngine to train(). `core.py`: compatibility imports. `examples/`: demos. `tests/`: unit tests.
