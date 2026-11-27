"""Local mock demonstrating the callback interface, not actual CAF integration."""
from cybergrpo.environment import make_episode, run_sandbox
from cybergrpo.rewards import RewardEngine, selection_reward, run_plan
from cybergrpo.adapters import adapt_judge, adapt_sandbox

engine = RewardEngine(
    judge=adapt_judge(lambda request: selection_reward(request['task'], request['selected_tools'])),
    sandbox=adapt_sandbox(run_sandbox),
)
print(run_plan(make_episode(0), '["discover_hosts", "scan_ports"]', engine))
