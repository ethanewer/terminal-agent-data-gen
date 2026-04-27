# Terminal Agent Data Gen

Generate synthetic terminal-agent rollout data from
`nvidia/Nemotron-Terminal-Synthetic-Tasks` with a recording API proxy in front of
DeepSeek V4.

The default config uses:

- dataset archive: `skill_based/easy.tar.gz`
- model: `deepseek-v4-flash`
- thinking: enabled, `high`
- harness: Pi CLI, `@mariozechner/pi-coding-agent@0.70.2`
- first-run task limit: `3`

## Quick Start

The DeepSeek key is loaded from `../.env` via `DEEPSEEK_API_KEY`.

```bash
uv run terminal-agent-data-gen inspect-config --config configs/smoke.toml
uv run terminal-agent-data-gen run --config configs/smoke.toml --limit 1 --dry-run
uv run terminal-agent-data-gen run --config configs/smoke.toml --limit 1
```

Use `--dry-run` to download/select/extract tasks and write manifests without
launching Pi or calling DeepSeek.

## Configuration

Edit `configs/smoke.toml` or pass CLI overrides:

```bash
uv run terminal-agent-data-gen run \
  --config configs/smoke.toml \
  --archive skill_based/mixed/debugging.tar.gz \
  --limit 3 \
  --concurrency 2 \
  --rollouts-per-task 1 \
  --model deepseek-v4-pro \
  --thinking high
```

Important config sections:

- `dataset`: Hugging Face repo, archive path, category filter, task IDs, limit.
- `model`: provider, model id, API key env var, thinking enabled/disabled,
  reasoning effort, pricing metadata.
- `agent`: harness kind, Pi package/version, system prompt overrides, append
  prompts, allowed tools, extensions, skills, prompt templates, extra Pi args.
- `recorder`: local proxy bind address and output directory.
- `run`: env file, prompt template, concurrency, rollouts per task, verification,
  stop-on-error behavior.

Useful CLI overrides:

- `--rollouts-per-task N`: repeat each selected dataset task with a unique
  rollout instance id. This is useful for repeated sampling and concurrency
  probes.
- `--verify` / `--no-verify`: run or skip the local task verifier after each
  rollout.
- `--timeout-seconds N`: override the per-rollout harness timeout. The default
  is 1800 seconds.

## How Recording Works

Pi is configured with a per-rollout `PI_CODING_AGENT_DIR/models.json` that
overrides the built-in `deepseek` provider `baseUrl` to the local recorder proxy.
Pi still uses its built-in DeepSeek model compatibility, including DeepSeek V4
thinking fields and reasoning effort mapping, but every API call goes through the
recorder before being forwarded to DeepSeek.

Each run writes:

- `manifest.json`: run-level config, task list, model metadata, agent metadata.
- `config.resolved.json`: fully resolved config.
- `api_calls.jsonl`: every recorded API request/response, including parsed
  JSON plus raw request bytes and raw non-stream response bytes as base64.
- `rollouts.jsonl`: one record per task rollout with `model`, `agent`,
  `task`, `harness`, optional `verification`, `conversations`, and
  `non_chat_api_calls`.
- `harness/<task_id>/`: Pi event stream, stderr, sessions, and Pi model config.

`conversations` is a list. A new conversation starts when the recorder sees a
non-append-only chat prefix, which captures compaction and branch-like changes.
The exact request bytes are saved for each API call, and parsed JSON is retained
for easy inspection of `messages` and `tools`. Non-stream API responses include
the same raw-byte base64 and hash fields; streaming responses keep exact
`chunks_base64` in order.

Credentials are never written; auth headers are redacted and Pi receives only a
dummy key for the local recorder.

DeepSeek pricing metadata is copied from the official model details page and is
for analysis only; re-check current pricing before cost-sensitive runs.

Environment files that are stored as base64-encoded binary fixtures are decoded
when their decoded bytes match the expected file magic, such as ZIP or gzip.
Text challenge data is left unchanged.

## Concurrency Research

These measurements were taken on this machine with the default Pi harness,
`deepseek-v4-flash`, thinking `high`, and file-operation tasks from
`skill_based/mixed/file_operations.tar.gz`. The harness timeout was the default
`1800` seconds unless explicitly stopped after a setting was already dirty.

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
  the full rollout stack: Pi processes, local recorder proxies, streaming
  forwarding, disk I/O, and DeepSeek responses under long high-thinking tasks.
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

- Use `--concurrency 128` for maximum clean data-generation throughput on this
  machine.
- Use `--concurrency 16 --verify` when you want verifier pass-rate measurements
  with less local contention and less disk churn.
- For fair pass-rate comparisons, keep the total rollout count and task mix the
  same across conditions. For example, compare 128 rollouts at concurrency 16
  against 128 rollouts at concurrency 128, not 128 against 16.
- Consider `--no-verify` during high-throughput generation and run verification
  as a separate pass if verifier throughput or resource isolation matters.

Operational notes:

- Pi event streams are capped per rollout, but full API request/response
  recording still creates large artifacts. The concurrency stress runs consumed
  about 100 GiB under `runs/concurrency_rollouts`.
- Keep an eye on `df -h .` before launching large batches. This workspace had
  only 54 GiB free after the stress tests.
- The recorder now binds proxy ports with OS-assigned port `0` and validates a
  per-proxy health token. This avoids the free-port race that appeared during
  the first `192` concurrency attempt.
