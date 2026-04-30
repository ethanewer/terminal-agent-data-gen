from __future__ import annotations

import argparse
import json
from pathlib import Path

from .config import apply_model_defaults, load_config
from .runner import run_generation


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Generate terminal-agent rollout data through a recording API proxy.")
    subparsers = parser.add_subparsers(dest="command")

    run = subparsers.add_parser("run", help="Run synthetic terminal-agent rollouts")
    run.add_argument("--config", type=Path, help="Path to TOML or JSON config")
    run.add_argument("--limit", type=int, help="Override dataset.task_limit")
    run.add_argument("--archive", help="Override dataset.archive_path, for example skill_based/mixed/debugging.tar.gz")
    run.add_argument("--category", help="Filter tasks by category inside an archive")
    run.add_argument("--task-id", action="append", help="Run only the specified task id; can be passed multiple times")
    run.add_argument("--model", help="Override model.id")
    run.add_argument("--context-window", type=int, help="Override model.context_window and harness model metadata")
    run.add_argument("--max-tokens", type=int, help="Override model.max_tokens and harness model metadata")
    run.add_argument("--tokenizer", help="Override model.tokenizer_id for chat-template sequence-length validation")
    run.add_argument("--tokenizer-revision", help="Override model.tokenizer_revision")
    run.add_argument("--trust-remote-code", action="store_true", help="Allow Hugging Face tokenizer remote code")
    run.add_argument("--max-sequence-length", type=int, help="Strict maximum chat-template sequence length; defaults to model.context_window when --tokenizer is set")
    run.add_argument("--thinking", choices=["off", "minimal", "low", "medium", "high", "xhigh", "max"], help="Override thinking setting")
    run.add_argument("--output-dir", type=Path, help="Override recorder.output_dir")
    run.add_argument("--concurrency", type=int, help="Override run.concurrency")
    run.add_argument("--agent-path", type=Path, help="Override agent.path with a Python file defining default, agent, or AGENT")
    run.add_argument("--compactor", help="Override agent.compactor with a dotted Python function path")
    run.add_argument("--rollouts-per-task", type=int, help="Repeat each selected dataset task this many times")
    run.add_argument("--timeout-seconds", type=int, help="Override per-rollout harness timeout")
    run.add_argument("--verify", action="store_true", help="Run task verifier after each rollout")
    run.add_argument("--no-verify", action="store_true", help="Skip task verifier after each rollout")
    run.add_argument("--smoke", action="store_true", help="Run the small debugging profile: 8 verified tasks at concurrency 8")
    run.add_argument("--dry-run", action="store_true", help="Prepare tasks and metadata without calling the harness/API")
    run.add_argument("--no-agent-preflight", action="store_true", help="Skip static agent metadata audit before generation")

    inspect = subparsers.add_parser("inspect-config", help="Print the resolved config")
    inspect.add_argument("--config", type=Path, help="Path to TOML or JSON config")

    return parser


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command is None:
        args.command = "run"

    config = load_config(getattr(args, "config", None))
    if getattr(args, "smoke", False):
        config.dataset.task_limit = 8
        config.run.concurrency = 8
        config.run.verify = True
    if getattr(args, "limit", None) is not None:
        config.dataset.task_limit = args.limit
    if getattr(args, "archive", None):
        config.dataset.archive_path = args.archive
    if getattr(args, "category", None):
        config.dataset.category = args.category
    if getattr(args, "task_id", None):
        config.dataset.task_ids = args.task_id
    if getattr(args, "model", None):
        config.model.id = args.model
        apply_model_defaults(config.model)
    if getattr(args, "context_window", None) is not None:
        config.model.context_window = args.context_window
    if getattr(args, "max_tokens", None) is not None:
        config.model.max_tokens = args.max_tokens
    if getattr(args, "tokenizer", None):
        config.model.tokenizer_id = args.tokenizer
    if getattr(args, "tokenizer_revision", None):
        config.model.tokenizer_revision = args.tokenizer_revision
    if getattr(args, "trust_remote_code", False):
        config.model.tokenizer_trust_remote_code = True
    if getattr(args, "max_sequence_length", None) is not None:
        config.model.max_sequence_length = args.max_sequence_length
    if getattr(args, "thinking", None):
        if args.thinking == "off":
            config.model.thinking_enabled = False
        else:
            config.model.thinking_enabled = True
            config.model.reasoning_effort = args.thinking
    if getattr(args, "output_dir", None):
        config.recorder.output_dir = str(args.output_dir)
    if getattr(args, "concurrency", None) is not None:
        config.run.concurrency = args.concurrency
    if getattr(args, "agent_path", None) is not None:
        config.agent.path = str(args.agent_path)
    if getattr(args, "compactor", None):
        config.agent.compactor = args.compactor
    if getattr(args, "rollouts_per_task", None) is not None:
        config.run.rollouts_per_task = args.rollouts_per_task
    if getattr(args, "timeout_seconds", None) is not None:
        config.agent.timeout_seconds = args.timeout_seconds
    if getattr(args, "verify", False):
        config.run.verify = True
    if getattr(args, "no_verify", False):
        config.run.verify = False
    if getattr(args, "no_agent_preflight", False):
        config.run.agent_preflight = False

    if args.command == "inspect-config":
        print(json.dumps(config.to_dict(), indent=2, sort_keys=True))
        return
    if args.command == "run":
        run_dir = run_generation(config, dry_run=args.dry_run)
        print(run_dir)
        return
    parser.error(f"Unknown command: {args.command}")
