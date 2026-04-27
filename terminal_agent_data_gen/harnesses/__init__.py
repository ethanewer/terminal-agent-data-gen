from .base import HarnessResult


def __getattr__(name: str):
    if name == "LocalAgentHarness":
        from .local_agent import LocalAgentHarness

        return LocalAgentHarness
    if name in {"Agent", "Bash", "Edit", "Find", "Grep", "Ls", "Read", "Tool", "Write"}:
        from . import agent_specs
        from . import tools

        try:
            return getattr(agent_specs, name)
        except AttributeError:
            return getattr(tools, name)
    raise AttributeError(name)


__all__ = ["Agent", "Bash", "Edit", "Find", "Grep", "HarnessResult", "LocalAgentHarness", "Ls", "Read", "Tool", "Write"]
