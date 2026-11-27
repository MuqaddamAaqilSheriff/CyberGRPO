"""Three simulated hosts, three tools, two task types. No network access."""
import json
import random
from dataclasses import dataclass, asdict

TOOLS = {
    'discover_hosts': 'Find active hosts. Run before scanning ports.',
    'scan_ports': 'Find open ports on discovered hosts.',
    'detect_services': 'Identify services on scanned ports.'
}

@dataclass
class Episode:
    task: str
    hosts: dict

    def to_json(self):
        return json.dumps(asdict(self), sort_keys=True)

    @classmethod
    def from_json(cls, text):
        return cls(**json.loads(text))


def make_episode(seed):
    rng = random.Random(seed)
    services = [(80, 'HTTP'), (22, 'SSH'), (443, 'HTTPS')]
    rng.shuffle(services)
    hosts = {name: {'port': port, 'service': service, 'active': rng.choice([True, True, False])}
             for name, (port, service) in zip(['Host-A', 'Host-B', 'Host-C'], services)}
    task = rng.choice(['Find all active hosts.', 'Find all active hosts with port 22 open.'])
    return Episode(task, hosts)


def task_messages(episode):
    descriptions = '\n'.join(f'{name}: {desc}' for name, desc in TOOLS.items())
    return [
        {'role': 'system', 'content': 'You are a planner for a simulated lab. Return only a JSON list of tool names in execution order. Select only available tools.'},
        {'role': 'user', 'content': f'Task: {episode.task}\nAvailable tools:\n{descriptions}'}
    ]


def format_prompt(episode, tokenizer):
    return tokenizer.apply_chat_template(task_messages(episode), tokenize=False,
        add_generation_prompt=True, enable_thinking=False)


def discover_hosts(hosts):
    return sorted(name for name, info in hosts.items() if info['active'])


def scan_ports(hosts, discovered):
    return {name: hosts[name]['port'] for name in discovered}


def detect_services(hosts, scanned):
    return {name: hosts[name]['service'] for name in scanned}


def run_sandbox(episode, plan):
    """Run ordered simulated tools and verify task evidence, including empty results."""
    hosts = episode.hosts
    discovered = ports = services = None
    trace = []
    for tool in plan:
        if tool == 'discover_hosts':
            discovered = discover_hosts(hosts)
            output = discovered
        elif tool == 'scan_ports' and discovered is not None:
            ports = scan_ports(hosts, discovered)
            output = ports
        elif tool == 'detect_services' and ports is not None:
            services = detect_services(hosts, ports)
            output = services
        else:
            trace.append({'tool': tool, 'error': 'Unavailable tool or missing prerequisite'})
            continue
        trace.append({'tool': tool, 'output': output})
    if episode.task == 'Find all active hosts.':
        expected = discover_hosts(hosts)
        observed = discovered
    else:
        expected = sorted(name for name, info in hosts.items() if info['active'] and info['port'] == 22)
        observed = None if ports is None else sorted(name for name, port in ports.items() if port == 22)
    success = observed is not None and observed == expected
    return {'success': success, 'observed': observed, 'expected': expected, 'trace': trace}
