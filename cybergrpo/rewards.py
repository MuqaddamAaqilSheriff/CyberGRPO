"""Two small rewards and the interface used by GRPO."""
import json
from .environment import Episode, TOOLS, run_sandbox


def parse_plan(text):
    try:
        plan = json.loads(text.strip())
    except (ValueError, TypeError):
        return None
    if not isinstance(plan, list) or not plan or len(plan) > len(TOOLS):
        return None
    if not all(isinstance(t, str) and t in TOOLS for t in plan):
        return None
    return plan


def selection_reward(task, plan):
    # Temporary reference rules for this two-task toy experiment only.
    required = ['discover_hosts'] if task == 'Find all active hosts.' else ['discover_hosts', 'scan_ports']
    if plan == required:
        return 1.0
    if any(tool in required for tool in plan):
        return 0.5
    return 0.0


class RewardEngine:
    def __init__(self, judge=selection_reward, sandbox=run_sandbox):
        self.judge = judge
        self.sandbox = sandbox

    def score(self, episode, completion):
        plan = parse_plan(completion)
        if plan is None:
            return 0.0, 0.0, {'success': False, 'trace': [], 'error': 'Invalid tool list'}
        r1 = float(self.judge(episode.task, plan))
        if not 0 <= r1 <= 1:
            raise ValueError('Judge reward must be between 0 and 1')
        result = self.sandbox(episode, plan)
        return r1, float(result['success']), result


def run_plan(episode, completion, engine=None):
    r1, r2, result = (engine or RewardEngine()).score(episode, completion)
    return {'plan': parse_plan(completion), 'reward_tool': r1,
            'reward_completion': r2, 'reward_total': 0.5*r1 + 0.5*r2, **result}


def make_reward_functions(engine):
    def reward_tool_selection(completions, episode, **kwargs):
        scores = []
        for text, output in zip(episode, completions):
            plan = parse_plan(output)
            score = 0.0 if plan is None else float(engine.judge(Episode.from_json(text).task, plan))
            if not 0 <= score <= 1:
                raise ValueError('Judge reward must be between 0 and 1')
            scores.append(score)
        return scores

    def reward_sandbox_completion(completions, episode, **kwargs):
        scores = []
        for text, output in zip(episode, completions):
            plan = parse_plan(output)
            scores.append(0.0 if plan is None else float(engine.sandbox(Episode.from_json(text), plan)['success']))
        return scores

    return reward_tool_selection, reward_sandbox_completion
