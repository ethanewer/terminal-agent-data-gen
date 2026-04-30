# Terminal Agent Data Gen

Generate synthetic terminal-agent rollout data from
`nvidia/Nemotron-Terminal-Synthetic-Tasks` with a recording API proxy in front of
DeepSeek V4.

The default config uses:

- dataset archive: `skill_based/medium_shard2.tar.gz`
- task sample: 256 shuffled medium tasks
- model: `deepseek-v4-flash`
- thinking: enabled, `high`
- harness: local modular Python terminal agent
- concurrency: 128
- verification: enabled

## Quick Start

The DeepSeek key is loaded from `../.env` via `DEEPSEEK_API_KEY`.

```bash
uv run terminal-agent-data-gen inspect-config
uv run terminal-agent-data-gen run --dry-run
uv run terminal-agent-data-gen run
```

Use `--dry-run` to download/select/extract tasks and write manifests without
launching the harness or calling DeepSeek.

For debugging, use the smoke profile. It runs 8 shuffled medium tasks with
verification enabled:

```bash
uv run terminal-agent-data-gen run --smoke --dry-run
uv run terminal-agent-data-gen run --smoke
```

## Configuration

The built-in defaults are the benchmark settings. Use `configs/smoke.toml`,
`--smoke`, or direct CLI overrides for smaller debugging runs:

```bash
uv run terminal-agent-data-gen run \
  --archive skill_based/mixed/debugging.tar.gz \
  --limit 8 \
  --concurrency 8 \
  --rollouts-per-task 1 \
  --model deepseek-v4-pro \
  --thinking high
```

Important config sections:

- `dataset`: Hugging Face repo, archive path, category filter, task IDs, limit.
- `model`: provider, model id, API key env var, thinking enabled/disabled,
  reasoning effort, optional Hugging Face tokenizer/max sequence length, pricing
  metadata.
- `agent`: harness kind, agent definition path, optional prompt/tool overrides,
  and rollout timeout.
- `recorder`: local proxy bind address and output directory.
- `run`: env file, prompt template, concurrency, rollouts per task, verification,
  stop-on-error behavior.

For large local benchmarks, `run.workspace_root` can place mutable rollout
workspaces outside the artifact directory, and `run.cleanup_workspaces = true`
removes each workspace after verification. The recorder also has optional
space-saving flags: `record_body_base64`, `record_request_body_json`, and
`record_api_calls_in_rollouts`. They default to full recording.

Useful CLI overrides:

- `--rollouts-per-task N`: repeat each selected dataset task with a unique
  rollout instance id. This is useful for repeated sampling and concurrency
  probes.
- `--verify` / `--no-verify`: run or skip the local task verifier after each
  rollout.
- `--context-window N`: override the model context window used by the local
  harness for compaction thresholds.
- `--tokenizer ID --max-sequence-length N`: count each chat sample with the
  Hugging Face tokenizer's chat template, for example `Qwen/Qwen3-8B`, and
  reject overlength samples before writing them as conversations. If
  `--tokenizer` is set without `--max-sequence-length`, the resolved
  `model.context_window` is used as the strict sequence cap. Local harnesses
  also cap `max_completion_tokens` to the remaining chat-template budget before
  every request.
- `--smoke`: run the debugging profile: 8 shuffled medium tasks, concurrency 8,
  verification enabled.
- `--timeout-seconds N`: override the per-rollout harness timeout. The default
  is 1800 seconds.

## Dataset Inventory

The Hugging Face dataset currently exposes these task archives:

| Archive | Tasks |
| --- | ---: |
| `skill_based/easy.tar.gz` | 44,969 |
| `skill_based/medium_shard1.tar.gz` | 159,004 |
| `skill_based/medium_shard2.tar.gz` | 44,745 |
| `skill_based/mixed/data_processing.tar.gz` | 1,000 |
| `skill_based/mixed/data_science.tar.gz` | 1,000 |
| `skill_based/mixed/debugging.tar.gz` | 1,000 |
| `skill_based/mixed/file_operations.tar.gz` | 997 |
| `skill_based/mixed/scientific_computing.tar.gz` | 1,000 |
| `skill_based/mixed/security.tar.gz` | 987 |

Across all archives there are 254,702 task entries. The archives reuse
`category/task_id` values heavily: there are 174,134 unique `category/task_id`
pairs, and 44,928 of those IDs appear in more than one archive. Treat
`category/task_id` as archive-local metadata, not as a globally unique task key.

The overlap is not exact task duplication. A full scan of every `instruction.md`
found 254,702 unique instruction hashes, with no duplicate instruction hashes
within or across archives. When the same `category/task_id` appears in multiple
archives, the task instruction differs.

The default benchmark samples 256 shuffled tasks from
`skill_based/medium_shard2.tar.gz`. Use `--archive`, `--limit`, `--task-id`,
`--rollouts-per-task`, or `--smoke` to choose other subsets or repeat selected
tasks.

## How Recording Works

The default `local` harness is a self-contained modular Python terminal agent.
It sends OpenAI-compatible non-streaming chat completion requests to the local
recorder proxy, then the recorder forwards them to DeepSeek.

The default agent definition keeps the built-in tool schemas/descriptions,
tool-result message format, DeepSeek V4 thinking fields, reasoning-effort
mapping, and compaction prompts in Python. The harness does not invoke `npx`,
npm, or any external agent package.

The default system prompt is static text defined in
`terminal_agent_data_gen/agent/agents/default.py`. Its only runtime substitution is
the rollout workspace path in `Current working directory: {cwd}`. It does not
inject date, project context, task data, or generated tool/guideline sections.

For DeepSeek thinking-mode tool use, assistant `reasoning_content` is preserved
and replayed through tool-call subturns, matching DeepSeek's required
multi-turn tool-call pattern.

Each run writes:

- `manifest.json`: run-level config, task list, model metadata, agent metadata.
- `config.resolved.json`: fully resolved config.
- `api_calls.jsonl`: every recorded API request/response, including parsed
  JSON plus raw request bytes and raw non-stream response bytes as base64.
- `rollouts.jsonl`: one record per task rollout with `model`, `agent`,
  `task`, `harness`, optional `verification`, `conversations`, and
  `non_chat_api_calls`. The `agent` object includes the resolved system prompt
  and resolved tool definitions for the rollout.
- `harness/<task_id>/`: agent event stream, stderr, sessions, child input, and
  model/provider config.

`conversations` is a list. A new conversation starts when the recorder sees a
non-append-only chat prefix, which captures compaction and branch-like changes.
Each conversation stores the latest exact `messages` and `tools` arrays passed
to the chat API for that conversation. The exact request bytes are saved for
each API call, and parsed JSON is retained for easy inspection. Non-stream API
responses include the same raw-byte base64 and hash fields; streaming responses
keep exact `chunks_base64` in order.

When compact recording is enabled with `record_body_base64 = false`,
`record_request_body_json = false`, or `record_api_calls_in_rollouts = false`,
the recorder preserves rollout messages/tool definitions and response JSON while
omitting duplicate raw payload fields and/or replacing per-rollout API-call
copies with compact call metadata. This is useful for large comparisons where
full raw recording would otherwise fill disk.

Credentials are never written; auth headers are redacted and the harness
receives only a dummy key for the local recorder.

Agent definitions are class-based internally. By default the agent uses
`Read()`, `Bash()`, `Edit()`, and `Write()`. Each tool lives in its own module under
`terminal_agent_data_gen/agent/tools/`.
Agent definitions live under `terminal_agent_data_gen/agent/agents/`; rollout metadata
records the agent file path, current git commit, dirty flag, and file content hash.

The model-facing prompt and tool surface can be changed from config without
editing harness runtime code:

```toml
[agent]
kind = "local"
path = "terminal_agent_data_gen/agent/agents/default.py"
compactor = "terminal_agent_data_gen.agent.compactors.default.compact_conversation"
system_prompt = "You are a focused terminal agent."

[agent.tool_names]
bash = "shell"

[agent.tool_descriptions]
read = "Read a UTF-8 text file, returning truncated content when needed."

[agent.tool_parameter_descriptions.read]
path = "Workspace-relative path to inspect."
```

The same surface can be defined directly in Python:

```python
from terminal_agent_data_gen.agent.agent import Agent
from terminal_agent_data_gen.agent.tools import Bash, Read

agent = Agent(
    system_prompt="You are a focused terminal agent.",
    tools=[
        Bash(
            tool_name="shell",
            tool_description="Run a shell command in the workspace.",
            command_description="Command to execute.",
            timeout_description="Optional timeout in seconds.",
        ),
        Read(
            tool_name="inspect",
            tool_description="Read a workspace file.",
            path_description="Workspace-relative path.",
            offset_description="First line to read, 1-indexed.",
            limit_description="Maximum number of lines.",
        ),
    ],
)
```

Add another agent definition under `terminal_agent_data_gen/agent/agents/` when you
want a different prompt/tool surface. Add another runtime implementation under
`terminal_agent_data_gen/agent/` only when you need different execution behavior.
At generation time, select any single-file agent with config `agent.path` or
`--agent-path path/to/agent.py`; the file can expose `default`, `agent`, or
`AGENT`.

100 additional generic harness variants live under
`terminal_agent_data_gen/agent/agents/diverse/`. They include Codex-style,
opencode-style, Gemini CLI-style, Qwen Code-style, Claude Code-style, hybrid,
slim, filesystem/shell-only, Aider-style, OpenHands/CodeAct-style,
SWE-agent-style, mini-SWE-agent-style, Cline-style, Roo-Code-style,
Continue-style, Goose-style surfaces, and the existing todo-planning agent. A
local Terminus-2-style tmux mono-tool harness lives under
`terminal_agent_data_gen/agent/agents/terminus_2/`. See
`terminal_agent_data_gen/agent/agents/diverse/README.md` for each selectable
diverse agent path and tool surface.

Compaction can be selected independently with config `agent.compactor` or
`--compactor`. Built-in options are:
`terminal_agent_data_gen.agent.compactors.default.compact_conversation`,
`terminal_agent_data_gen.agent.compactors.codex.compact_conversation`,
`terminal_agent_data_gen.agent.compactors.opencode.compact_conversation`, and
`terminal_agent_data_gen.agent.compactors.terminus_2.compact_conversation`.

DeepSeek pricing metadata is copied from the official model details page and is
for analysis only; re-check current pricing before cost-sensitive runs.

Environment files that are stored as base64-encoded binary fixtures are decoded
when their decoded bytes match the expected file magic, such as ZIP or gzip.
Text challenge data is left unchanged.

## Agent Comparison

These runs compare the three local agent definitions on the default 256-task
medium subset from `skill_based/medium_shard2.tar.gz`, using
`deepseek-v4-flash`, thinking `high`, concurrency `128`, verification enabled,
and the same shuffled task order. The comparison used isolated workspaces under
`/tmp/terminal-agent-data-gen-agent-compare-workspaces`. The bash-only and todo
runs used compact recording and workspace cleanup to avoid disk exhaustion; the
model-facing prompts, tool schemas, task set, verifier, timeout, and concurrency
were unchanged.

An earlier non-isolated attempt was discarded because agent shell commands were
able to mutate shared user/package directories. The benchmark below uses the
isolated reruns only.

| Agent | Tools | Harness | Verification | Pass rate | Median | P90 | Wall time |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: |
| `default.py` | `read`, `bash`, `edit`, `write` | 255 success, 1 timeout | 82 pass, 99 fail, 75 skipped | 32.0% of all tasks, 45.3% checked | 245.6s | 648.4s | 34.4m |
| `bash_only.py` | `bash` | 255 success, 1 timeout | 143 pass, 113 fail | 55.9% | 252.6s | 584.0s | 35.4m |
| `diverse/todo.py` | `read`, `bash`, `edit`, `write`, `update_plan` | 254 success, 2 timeout | 129 pass, 127 fail | 50.4% | 224.7s | 526.3s | 36.1m |

Observed tool behavior:

- `bash_only.py` exposed only the bash tool and had the best verifier pass rate.
- `diverse/todo.py` called `update_plan` in 251/256 rollouts, 1050 calls total, with no
  detected plan validation errors.
- The todo tool description includes concrete few-shot examples, and its schema
  uses `plan` description `The list of steps` and status enum
  `pending`, `in_progress`, `completed`.
- Recorded API statuses were: default 10,956 HTTP 200 and 1 HTTP 413;
  bash-only 9,290 HTTP 200 and 1 HTTP 500; todo 10,067 HTTP 200 and
  11 HTTP 599 transport errors.
- `default.py` produced 75 verifier skips even though all selected task
  manifests included tests. The skipped records had missing verifier files at
  verification time, so compare it using both all-task and checked-task pass
  rates.

Passes by task category:

| Category | Tasks | `default.py` | `bash_only.py` | `diverse/todo.py` |
| --- | ---: | ---: | ---: | ---: |
| data_processing | 29 | 14 | 21 | 19 |
| data_querying | 37 | 13 | 16 | 21 |
| data_science | 31 | 13 | 21 | 20 |
| debugging | 18 | 1 | 8 | 6 |
| dependency_management | 23 | 2 | 3 | 2 |
| file_operations | 24 | 8 | 17 | 13 |
| scientific_computing | 36 | 17 | 26 | 25 |
| security | 29 | 5 | 12 | 9 |
| software_engineering | 29 | 9 | 19 | 14 |

Local artifact directories for this comparison (under ignored `runs/`):

- `runs/agent-compare-20260428-isolated/default/run-2026-04-28T040216350Z-f8bc0dee`
- `runs/agent-compare-20260428-isolated/bash_only/run-2026-04-28T044845103Z-34dc4268`
- `runs/agent-compare-20260428-isolated/todo/run-2026-04-28T052504913Z-6ad3e933`
- `runs/agent-compare-20260428-isolated/comparison-summary.json`

## Concurrency Research

These measurements were taken on this machine with the previous npm-backed Pi
CLI harness, `deepseek-v4-flash`, thinking `high`, and file-operation tasks from
`skill_based/mixed/file_operations.tar.gz`. The harness timeout was the default
`1800` seconds unless explicitly stopped after a setting was already dirty.
Treat the exact concurrency numbers as historical for that rollout stack; rerun
the probe before relying on exact limits for the Python harness.

Current local Python harness validation, using the same three task IDs as the
previous 128-concurrency baseline (`file_operations_task_0163`,
`file_operations_task_0873`, `file_operations_task_0289`), 43 rollouts per task,
verification enabled, and concurrency `128`:

- Harness results: 129/129 success.
- API transport: 2721/2721 chat calls returned HTTP 200.
- Verifier pass rate: 115/129 passed, 14/129 failed (89.15%).
- Previous npm-backed Pi baseline on the same task mix: 112/129 passed
  (86.82%).
- DeepSeek thinking/tool replay check: 31,597 assistant tool-call messages were
  replayed in recorded requests; none were missing `reasoning_content`.

Current machine snapshot:

- CPU: AMD Ryzen Threadripper PRO 5975WX 32-Cores
- Physical cores: 32
- Logical CPUs: 64
- Memory: 125 GiB total, 117 GiB available at the latest idle snapshot
- Swap: 2.0 GiB total
- Root filesystem: 1.9 TiB total, 54 GiB available after the stress runs

Summary:

- Clean maximum tested rollout concurrency: `128`.
- `160` and `192` are not clean for this setup. Both produced recorder forward
  failures recorded as HTTP `599` with `ReadError('')`.
- Tiny direct API-only probes did not find a DeepSeek account-side concurrency
  cap through `512` simultaneous small requests. The practical limit here is
  the full rollout stack: agent processes, local recorder proxies, forwarding,
  disk I/O, and DeepSeek responses under long high-thinking tasks.
- Verifier pass rate should not be used as the primary concurrency limit signal.
  Up to `128`, transport was clean and verifier failures looked like stochastic
  model/agent solution-quality variance. At `160+`, API/recorder errors can
  directly corrupt rollout quality.

Measured rollout runs:

| Concurrency | Rollouts | Verification | API statuses | Harness result | Notes |
| ---: | ---: | --- | --- | --- | --- |
| 4 | 4 | 3 pass, 1 fail | 90 HTTP 200 | 4 success | One task-specific verifier failure. |
| 16 | 48 | 48 pass | 986 HTTP 200 | 48 success | Clean; best verified batch. |
| 64 | 96 | 85 pass, 11 fail | 1885 HTTP 200 | 96 success | Transport clean; verifier variance. |
| 96 | 96 | 84 pass, 12 fail | 2101 HTTP 200 | 96 success | Transport clean; verifier variance. |
| 128 | 129 | 112 pass, 17 fail | 2733 HTTP 200 | 129 success | Highest clean setting tested. |
| 160 | Partial | not run | 1588 HTTP 200, 6 HTTP 599 | partial, stopped | Dirty: `ReadError('')`; stopped early. |
| 192 | 192 | not run | 4020 HTTP 200, 9 HTTP 599 | 192 success | Dirty: `ReadError('')`. |

Recommended settings:

- The built-in benchmark default uses `--concurrency 128`, verification
  enabled, and 256 shuffled medium tasks.
- Use `--smoke` or `--config configs/smoke.toml` for debugging. The smoke
  profile uses 8 shuffled medium tasks with verification enabled.
- Use lower concurrency, for example `--concurrency 16`, when you want
  verifier pass-rate measurements with less local contention and less disk
  churn.
- For fair pass-rate comparisons, keep the total rollout count and task mix the
  same across conditions. For example, compare 128 rollouts at concurrency 16
  against 128 rollouts at concurrency 128, not 128 against 16.
- Use `--no-verify` only when intentionally collecting unverified high-throughput
  rollouts or when verification will be run separately.

Operational notes:

- Harness event streams are capped per rollout, but full API request/response
  recording still creates large artifacts. The concurrency stress runs consumed
  about 100 GiB under `runs/concurrency_rollouts`.
- Keep an eye on `df -h .` before launching large batches. This workspace had
  only 54 GiB free after the stress tests.
- The recorder now binds proxy ports with OS-assigned port `0` and validates a
  per-proxy health token. This avoids the free-port race that appeared during
  the first `192` concurrency attempt.
