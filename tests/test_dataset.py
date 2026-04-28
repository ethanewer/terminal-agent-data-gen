from __future__ import annotations

import io
import base64
import tarfile
import zipfile
from pathlib import Path

from terminal_agent_data_gen.config import DatasetConfig, RunConfig
from terminal_agent_data_gen.dataset import extract_task, prepare_tasks, select_task_candidates


def test_extract_task_prepares_workspace_without_solution(tmp_path: Path) -> None:
    archive = tmp_path / "tasks.tar.gz"
    with tarfile.open(archive, "w:gz") as tar:
        _add_file(tar, "./easy_5000/data_science/task_0001/instruction.md", "make answer.txt\n")
        _add_file(tar, "./easy_5000/data_science/task_0001/task.toml", 'name = "demo"\n')
        _add_file(tar, "./easy_5000/data_science/task_0001/environment/files/input.txt", "input\n")
        _add_file(tar, "./easy_5000/data_science/task_0001/tests/test.sh", "test -f answer.txt\n")
        _add_file(tar, "./easy_5000/data_science/task_0001/solution/answer.txt", "secret\n")

    candidates = select_task_candidates(archive, DatasetConfig(task_limit=1))
    task = extract_task(archive, candidates[0], RunConfig(), tmp_path / "run", 1)

    assert task.task_id == "task_0001"
    assert (task.workspace_dir / "input.txt").read_text(encoding="utf-8") == "input\n"
    assert (task.workspace_dir / ".task" / "tests" / "test.sh").exists()
    assert not (task.workspace_dir / "solution").exists()
    assert not (task.source_dir / "solution").exists()
    assert "Task ID: task_0001" in task.prompt


def test_extract_task_decodes_base64_binary_environment_files(tmp_path: Path) -> None:
    archive = tmp_path / "tasks.tar.gz"
    zip_buffer = io.BytesIO()
    with zipfile.ZipFile(zip_buffer, "w") as zf:
        zf.writestr("input.txt", "payload")
    encoded_zip = base64.b64encode(zip_buffer.getvalue()).decode("ascii")

    with tarfile.open(archive, "w:gz") as tar:
        _add_file(tar, "./file_operations/task_0002/instruction.md", "extract archive\n")
        _add_file(tar, "./file_operations/task_0002/environment/files/archive.zip", encoded_zip)

    candidates = select_task_candidates(archive, DatasetConfig(task_limit=1))
    task = extract_task(archive, candidates[0], RunConfig(), tmp_path / "run", 1)

    assert task.decoded_environment_files == ["archive.zip"]
    with zipfile.ZipFile(task.workspace_dir / "archive.zip") as zf:
        assert zf.read("input.txt") == b"payload"


def test_prepare_tasks_extracts_selected_tasks_in_batch(tmp_path: Path) -> None:
    cache_dir = tmp_path / "cache"
    archive = cache_dir / "nvidia__Nemotron-Terminal-Synthetic-Tasks" / "main" / "tasks.tar.gz"
    archive.parent.mkdir(parents=True)
    with tarfile.open(archive, "w:gz") as tar:
        _add_file(tar, "./medium/data_science/task_0001/instruction.md", "make one\n")
        _add_file(tar, "./medium/data_science/task_0001/environment/files/input.txt", "one\n")
        _add_file(tar, "./medium/data_science/task_0001/solution/answer.txt", "secret\n")
        _add_file(tar, "./medium/debugging/task_0002/instruction.md", "make two\n")
        _add_file(tar, "./medium/debugging/task_0002/environment/files/input.txt", "two\n")

    tasks = prepare_tasks(
        DatasetConfig(cache_dir=str(cache_dir), archive_path="tasks.tar.gz", task_limit=2, shuffle=False),
        RunConfig(rollouts_per_task=2),
        tmp_path / "run",
    )

    assert [task.instance_id for task in tasks] == ["task_0001", "task_0001-r002", "task_0002", "task_0002-r002"]
    assert [task.category for task in tasks] == ["data_science", "data_science", "debugging", "debugging"]
    assert all((task.workspace_dir / "input.txt").exists() for task in tasks)
    assert all(not (task.source_dir / "solution").exists() for task in tasks)


def test_prepare_tasks_can_place_workspaces_outside_run_dir(tmp_path: Path) -> None:
    cache_dir = tmp_path / "cache"
    archive = cache_dir / "nvidia__Nemotron-Terminal-Synthetic-Tasks" / "main" / "tasks.tar.gz"
    archive.parent.mkdir(parents=True)
    with tarfile.open(archive, "w:gz") as tar:
        _add_file(tar, "./medium/data_science/task_0001/instruction.md", "make one\n")
        _add_file(tar, "./medium/data_science/task_0001/environment/files/input.txt", "one\n")

    run_dir = tmp_path / "run"
    workspace_root = tmp_path / "isolated-workspaces"
    tasks = prepare_tasks(
        DatasetConfig(cache_dir=str(cache_dir), archive_path="tasks.tar.gz", task_limit=1, shuffle=False),
        RunConfig(workspace_root=str(workspace_root)),
        run_dir,
    )

    assert tasks[0].source_dir == run_dir / "tasks" / "0001-task_0001"
    assert tasks[0].workspace_dir == workspace_root / run_dir.name / "0001-task_0001"
    assert (tasks[0].workspace_dir / "input.txt").read_text(encoding="utf-8") == "one\n"


def _add_file(tar: tarfile.TarFile, name: str, text: str) -> None:
    data = text.encode("utf-8")
    info = tarfile.TarInfo(name)
    info.size = len(data)
    tar.addfile(info, io.BytesIO(data))
