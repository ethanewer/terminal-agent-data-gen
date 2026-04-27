from .base import HarnessResult


def __getattr__(name: str):
    if name == "PiHarness":
        from .pi import PiHarness

        return PiHarness
    raise AttributeError(name)


__all__ = ["HarnessResult", "PiHarness"]
