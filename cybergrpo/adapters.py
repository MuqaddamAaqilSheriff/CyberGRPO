"""Optional callback adapters; external CAF integration is not implemented."""
from .environment import TOOLS


def adapt_judge(callback):
    def judge(task, plan):
        return callback({'task': task, 'available_tools': dict(TOOLS), 'selected_tools': plan})
    return judge


def adapt_sandbox(callback):
    # Callback must return a dict with independently verified boolean 'success'.
    def sandbox(episode, plan):
        result = callback(episode, plan)
        if not isinstance(result.get('success'), bool):
            raise ValueError('Sandbox must return a boolean success value')
        return result
    return sandbox
