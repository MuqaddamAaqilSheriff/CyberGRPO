import json
import pytest
from cybergrpo.environment import Episode, make_episode, task_messages, TOOLS
from cybergrpo.rewards import run_plan, make_reward_functions, RewardEngine

HOSTS = {'A': {'active': True, 'port': 22, 'service': 'SSH'}, 'B': {'active': True, 'port': 80, 'service': 'HTTP'}}
TASK1 = 'Find all active hosts.'
TASK2 = 'Find all active hosts with port 22 open.'

@pytest.mark.parametrize('task,plan,r1,r2', [
    (TASK1, ['discover_hosts'], 1, 1),
    (TASK2, ['discover_hosts', 'scan_ports'], 1, 1),
    (TASK2, ['discover_hosts'], .5, 0),
    (TASK2, ['scan_ports', 'discover_hosts'], .5, 0),
    (TASK2, ['detect_services'], 0, 0),
    (TASK1, ['discover_hosts','scan_ports'], .5, 1),
    (TASK2, ['discover_hosts','scan_ports','detect_services'], .5, 1),
    (TASK2, ['unknown'], 0, 0),
    (TASK1, [], 0, 0),
])
def test_rewards(task, plan, r1, r2):
    result = run_plan(Episode(task, HOSTS), json.dumps(plan))
    assert (result['reward_tool'], result['reward_completion'], result['reward_total']) == (r1,r2,.5*r1+.5*r2)

def test_empty_answer_requires_evidence():
    ep = Episode(TASK2, {'A': {'active': False, 'port': 22, 'service': 'SSH'}})
    assert run_plan(ep, '["discover_hosts", "scan_ports"]')['success']
    assert not run_plan(ep, '["discover_hosts"]')['success']

def test_dataset_and_callbacks():
    ep = make_episode(42)
    assert Episode.from_json(ep.to_json()) == ep
    assert len(TOOLS) == 3
    assert 'Host-A' not in str(task_messages(ep))
    f1, f2 = make_reward_functions(RewardEngine())
    output = '["discover_hosts", "scan_ports"]'
    result = run_plan(ep, output)
    assert f1([output], [ep.to_json()]) == [result['reward_tool']]
    assert f2([output], [ep.to_json()]) == [result['reward_completion']]
