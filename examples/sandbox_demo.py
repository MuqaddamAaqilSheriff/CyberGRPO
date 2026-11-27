import json
from cybergrpo.environment import make_episode
from cybergrpo.rewards import run_plan

for seed in range(2):
    ep = make_episode(seed)
    print('\nTASK:', ep.task)
    for plan in [['discover_hosts'], ['discover_hosts', 'scan_ports'], ['detect_services']]:
        print(json.dumps(run_plan(ep, json.dumps(plan)), indent=2))
