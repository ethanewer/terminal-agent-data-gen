# Terminus-2 Local Harness

This package contains the local Harbor Terminus-2-style harness.

Select it with:

```toml
[agent]
path = "terminal_agent_data_gen/agent/agents/terminus_2/__init__.py"
extra_args = ["--max-turns", "1000"]
```

Unlike the `diverse/` function-calling agents, this harness uses a mono-tool tmux keystroke loop. It prompts the model for JSON batches with `analysis`, `plan`, `commands`, and optional `task_complete`, then sends `commands[].keystrokes` to a tmux session in the rollout workspace.

The parser and prompt behavior are adapted from public Harbor Terminus-2 sources under Apache-2.0. Model calls still go through this repository's OpenAI-compatible recorder proxy.
