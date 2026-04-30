from __future__ import annotations

import importlib
import importlib.util
import subprocess
import shutil
import uuid
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from .config import AppConfig
from .dataset import TaskSpec, prepare_tasks
from .agent.agent import Agent
from .agent.base import AgentHarness, HarnessResult
from .recorder import RecorderProxy, RecorderStore
from .sequence import SequenceLengthValidator
from .util import monotonic_ms, utc_now, write_json


def run_generation(config: AppConfig, dry_run: bool = False) -> Path:
    run_id = f"{config.run.id_prefix}-{utc_now().replace(':', '').replace('.', '')}-{uuid.uuid4().hex[:8]}"
    run_dir = (Path(config.recorder.output_dir) / run_id).resolve()
    run_dir.mkdir(parents=True, exist_ok=True)
    write_json(run_dir / "config.resolved.json", config.to_dict())
    manifest: dict[str, Any] = {
        "schema_version": 1,
        "run_id": run_id,
        "started_at": utc_now(),
        "status": "running",
        "config_path": str(run_dir / "config.resolved.json"),
        "dataset": config.dataset.__dict__,
        "model": config.model_metadata(),
        "agent": config.agent_metadata(),
    }
    write_json(run_dir / "manifest.json", manifest)

    tasks = prepare_tasks(config.dataset, config.run, run_dir)
    manifest["task_count"] = len(tasks)
    manifest["tasks"] = [task.metadata() for task in tasks]
    write_json(run_dir / "manifest.json", manifest)
    if config.run.agent_preflight:
        manifest["agent_preflight"] = _run_agent_preflight(config, run_dir)
        write_json(run_dir / "manifest.json", manifest)
    if dry_run:
        manifest["status"] = "dry-run"
        manifest["ended_at"] = utc_now()
        write_json(run_dir / "manifest.json", manifest)
        return run_dir

    api_key = config.api_key()
    if not api_key:
        raise RuntimeError(f"Missing API key in env var {config.model.api_key_env}; checked {config.run.env_file}")

    store = RecorderStore(
        run_dir,
        record_body_base64=config.recorder.record_body_base64,
        record_request_body_json=config.recorder.record_request_body_json,
        record_api_calls_in_rollouts=config.recorder.record_api_calls_in_rollouts,
        sequence_validator=SequenceLengthValidator.from_config(config),
    )
    successes = 0
    failures = 0
    concurrency = max(1, int(config.run.concurrency))
    manifest["concurrency"] = concurrency
    manifest["recorder"] = "one proxy per rollout"
    write_json(run_dir / "manifest.json", manifest)

    if concurrency == 1:
        for task in tasks:
            record = _run_one_task(run_id, run_dir, config, store, task)
            if record["harness"]["status"] == "success":
                successes += 1
            else:
                failures += 1
                if config.run.stop_on_error:
                    break
    else:
        with ThreadPoolExecutor(max_workers=concurrency) as executor:
            futures = [executor.submit(_run_one_task, run_id, run_dir, config, store, task) for task in tasks]
            for future in as_completed(futures):
                record = future.result()
                if record["harness"]["status"] == "success":
                    successes += 1
                else:
                    failures += 1
                    if config.run.stop_on_error:
                        for pending in futures:
                            pending.cancel()
                        break

    manifest["status"] = "success" if failures == 0 else "completed_with_errors"
    manifest["ended_at"] = utc_now()
    manifest["successes"] = successes
    manifest["failures"] = failures
    write_json(run_dir / "manifest.json", manifest)
    return run_dir


def _run_agent_preflight(config: AppConfig, run_dir: Path) -> dict[str, Any]:
    from .agent.audit import AgentPath, inspect_agent_metadata

    harness = _build_harness(config)
    workspace = run_dir / "_agent_preflight_workspace"
    workspace.mkdir(parents=True, exist_ok=True)
    task = TaskSpec(
        task_id="agent-preflight",
        instance_id="agent-preflight",
        rollout_index=0,
        category="agent_preflight",
        archive_path="agent-preflight",
        archive_member_dir="agent-preflight",
        source_dir=workspace,
        workspace_dir=workspace,
        instruction="Inspect agent metadata only.",
        task_toml={},
        source_files=[],
        workspace_files=[],
        skipped_source_dirs=[],
        prompt="Inspect agent metadata only.",
    )
    rollout_dir = run_dir / "_agent_preflight"
    metadata = {
        **config.agent_metadata(),
        **harness.metadata(),
        **harness.rollout_metadata(task, config, rollout_dir),
    }
    agent_path = AgentPath(Path(config.agent.path).stem, config.agent.path, "function")
    issues = inspect_agent_metadata(agent_path, metadata)
    report = {
        "agent_path": config.agent.path,
        "issue_count": len(issues),
        "issues": issues,
    }
    write_json(run_dir / "agent_preflight.json", report)
    errors = [issue for issue in issues if issue.get("severity") == "error"]
    if errors:
        raise RuntimeError(f"Agent preflight failed with {len(errors)} error(s); see {run_dir / 'agent_preflight.json'}")
    return report


def _run_one_task(run_id: str, run_dir: Path, config: AppConfig, store: RecorderStore, task: TaskSpec) -> dict[str, Any]:
    harness = _build_harness(config)
    rollout_id = f"{run_id}-{task.instance_id}"
    rollout_dir = run_dir / "harness" / task.instance_id
    rollout_dir.mkdir(parents=True, exist_ok=True)
    agent_metadata = {
        **config.agent_metadata(),
        **harness.metadata(),
        **harness.rollout_metadata(task, config, rollout_dir),
    }
    store.begin_rollout(
        rollout_id=rollout_id,
        task=task.metadata(),
        model=config.model_metadata(),
        agent=agent_metadata,
        active_key=rollout_id,
    )
    harness_result: HarnessResult | None = None
    verification: dict[str, Any] | None = None
    try:
        with RecorderProxy(config, store, active_key=rollout_id) as proxy:
            harness_result = harness.run(task, config, proxy.base_url, rollout_dir)
        if config.run.verify:
            verification = verify_task(task, rollout_dir)
    except Exception as exc:  # pragma: no cover - live-run safety
        harness_result = HarnessResult(
            status="error",
            exit_code=None,
            started_at=utc_now(),
            ended_at=utc_now(),
            duration_ms=0,
            command=[],
            cwd=str(task.workspace_dir),
            error=repr(exc),
        )
    record = store.finish_rollout(run_id, harness_result.to_dict(), verification, active_key=rollout_id)
    if config.run.cleanup_workspaces:
        shutil.rmtree(task.workspace_dir, ignore_errors=True)
    return record


def _build_harness(config: AppConfig) -> AgentHarness:
    if config.agent.kind != "local":
        raise ValueError(f"Unsupported harness kind: {config.agent.kind}")
    return _load_agent_harness(config.agent.path)


def _load_agent_harness(path_value: str) -> AgentHarness:
    path = Path(path_value)
    if not path.is_absolute():
        path = (Path(__file__).resolve().parents[1] / path).resolve()
    module = _load_module_from_path(path)
    harness = getattr(module, "default", None) or getattr(module, "agent", None) or getattr(module, "AGENT", None)
    if harness is None:
        raise ValueError(f"Agent file must define `default`, `agent`, or `AGENT`: {path}")
    if isinstance(harness, Agent) and harness.source_path is None:
        harness.source_path = str(path)
    return harness


def _load_module_from_path(path: Path):
    repo_root = Path(__file__).resolve().parents[1]
    try:
        relative = path.relative_to(repo_root).with_suffix("")
        parts = relative.parts[:-1] if relative.name == "__init__" else relative.parts
        module_name = ".".join(parts)
    except ValueError:
        module_name = None
    if module_name:
        return importlib.import_module(module_name)
    spec = importlib.util.spec_from_file_location(f"terminal_agent_data_gen_external_agent_{path.stem}", path)
    if spec is None or spec.loader is None:
        raise ValueError(f"Could not load agent file: {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def verify_task(task: TaskSpec, rollout_dir: Path) -> dict[str, Any]:
    test_script = task.workspace_dir / ".task" / "tests" / "test.sh"
    test_outputs = task.workspace_dir / ".task" / "tests" / "test_outputs.py"
    result: dict[str, Any] = {
        "available": test_script.exists() or test_outputs.exists(),
        "started_at": utc_now(),
        "ended_at": None,
        "status": "skipped",
        "exit_code": None,
        "stdout_path": None,
        "stderr_path": None,
        "duration_ms": 0,
        "mode": None,
    }
    if not test_outputs.exists() and not test_script.exists():
        result["ended_at"] = utc_now()
        return result
    stdout_path = rollout_dir / "verify-stdout.txt"
    stderr_path = rollout_dir / "verify-stderr.txt"
    start_ms = monotonic_ms()
    if test_outputs.exists():
        proc = _run_local_pytest_verifier(task, rollout_dir, stdout_path, stderr_path)
        result["mode"] = "local-pytest-path-rewrite"
    else:
        with stdout_path.open("w", encoding="utf-8") as stdout, stderr_path.open("w", encoding="utf-8") as stderr:
            proc = subprocess.run(["bash", str(test_script)], cwd=task.workspace_dir, stdout=stdout, stderr=stderr, text=True)
        result["mode"] = "test-sh"
    result.update(
        {
            "ended_at": utc_now(),
            "status": "success" if proc.returncode == 0 else "failed",
            "exit_code": proc.returncode,
            "stdout_path": str(stdout_path),
            "stderr_path": str(stderr_path),
            "duration_ms": monotonic_ms() - start_ms,
        }
    )
    return result


def _run_local_pytest_verifier(task: TaskSpec, rollout_dir: Path, stdout_path: Path, stderr_path: Path) -> subprocess.CompletedProcess[str]:
    test_dir = task.workspace_dir / ".task" / "tests"
    source = test_dir / "test_outputs.py"
    local_dir = rollout_dir / "local-verifier"
    local_dir.mkdir(parents=True, exist_ok=True)
    logs_dir = local_dir / "logs"
    logs_dir.mkdir(parents=True, exist_ok=True)
    rewritten = local_dir / "test_outputs_local.py"
    text = source.read_text(encoding="utf-8")
    replacements = {
        '"/app': f'"{task.workspace_dir}',
        "'/app": f"'{task.workspace_dir}",
        '"/tests': f'"{test_dir}',
        "'/tests": f"'{test_dir}",
        '"/logs': f'"{logs_dir}',
        "'/logs": f"'{logs_dir}",
    }
    for old, new in replacements.items():
        text = text.replace(old, new)
    rewritten.write_text(text, encoding="utf-8")
    command = _pytest_command(test_dir, rewritten)
    with stdout_path.open("w", encoding="utf-8") as stdout, stderr_path.open("w", encoding="utf-8") as stderr:
        return subprocess.run(
            command,
            cwd=task.workspace_dir,
            stdout=stdout,
            stderr=stderr,
            text=True,
        )


def _pytest_command(test_dir: Path, rewritten: Path) -> list[str]:
    requirements = _read_test_requirements(test_dir / "test_requirements.txt")
    if shutil.which("uv"):
        command = ["uv", "run", "--with", "pytest"]
        for requirement in requirements:
            command.extend(["--with", requirement])
        command.extend(["python", "-m", "pytest", str(rewritten), "-q"])
        return command
    return ["python3", "-m", "pytest", str(rewritten), "-q"]


def _read_test_requirements(path: Path) -> list[str]:
    if not path.exists():
        return []
    requirements: list[str] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        requirements.append(line)
    return requirements
