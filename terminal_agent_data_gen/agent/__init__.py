from importlib import import_module

from .base import HarnessResult


def __getattr__(name: str):
    if name == "Agent":
        agent = import_module(".agent", __name__)
        return getattr(agent, name)
    if name in {"DefaultAgentHarness", "default"}:
        default_module = import_module("terminal_agent_data_gen.agent.agents.default")
        return getattr(default_module, name)
    if name == "Runtime":
        runtime = import_module(".runtime", __name__)
        return getattr(runtime, name)
    if name in {"Bash", "Edit", "Find", "Grep", "Ls", "Read", "Tool", "ToolDefinition", "UpdatePlan", "Write"}:
        tools = import_module(".tools", __name__)
        return getattr(tools, name)
    raise AttributeError(name)


__all__ = [
    "Agent",
    "Bash",
    "DefaultAgentHarness",
    "Edit",
    "Find",
    "Grep",
    "HarnessResult",
    "Ls",
    "Read",
    "Runtime",
    "Tool",
    "ToolDefinition",
    "UpdatePlan",
    "Write",
    "default",
]
