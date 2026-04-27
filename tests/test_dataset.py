from __future__ import annotations

import io
import base64
import tarfile
import zipfile
from pathlib import Path

from terminal_agent_data_gen.config import DatasetConfig, RunConfig
from terminal_agent_data_gen.dataset import extract_task, select_task_candidates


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


def _add_file(tar: tarfile.TarFile, name: str, text: str) -> None:
    data = text.encode("utf-8")
    info = tarfile.TarInfo(name)
    info.size = len(data)
    tar.addfile(info, io.BytesIO(data))
