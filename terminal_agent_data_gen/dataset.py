from __future__ import annotations

import random
import shutil
import tarfile
import base64
import binascii
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from typing import Any
from urllib.parse import quote

import httpx

from .config import DatasetConfig, RunConfig
from .util import bytes_sha256, safe_relative_path, utc_now

try:
    import tomllib
except ModuleNotFoundError:  # pragma: no cover
    import tomli as tomllib


@dataclass
class TaskSpec:
    task_id: str
    instance_id: str
    rollout_index: int
    category: str
    archive_path: str
    archive_member_dir: str
    source_dir: Path
    workspace_dir: Path
    instruction: str
    task_toml: dict[str, Any]
    source_files: list[str]
    workspace_files: list[str]
    skipped_source_dirs: list[str]
    prompt: str
    decoded_environment_files: list[str] = field(default_factory=list)

    def metadata(self) -> dict[str, Any]:
        return {
            "task_id": self.task_id,
            "instance_id": self.instance_id,
            "rollout_index": self.rollout_index,
            "category": self.category,
            "archive_path": self.archive_path,
            "archive_member_dir": self.archive_member_dir,
            "source_dir": str(self.source_dir),
            "workspace_dir": str(self.workspace_dir),
            "instruction": self.instruction,
            "task_toml": self.task_toml,
            "source_files": self.source_files,
            "workspace_files": self.workspace_files,
            "skipped_source_dirs": self.skipped_source_dirs,
            "decoded_environment_files": self.decoded_environment_files,
        }


@dataclass(frozen=True)
class TaskCandidate:
    task_id: str
    category: str
    member_dir: str


@dataclass(frozen=True)
class _ExtractionRequest:
    candidate: TaskCandidate
    index: int
    rollout_index: int


@dataclass
class _ExtractionContext:
    request: _ExtractionRequest
    instance_id: str
    source_dir: Path
    workspace_dir: Path
    source_files: list[str] = field(default_factory=list)


def download_archive(config: DatasetConfig) -> Path:
    cache_dir = Path(config.cache_dir) / config.repo_id.replace("/", "__") / config.revision
    archive_path = cache_dir / config.archive_path
    if archive_path.exists():
        return archive_path

    archive_path.parent.mkdir(parents=True, exist_ok=True)
    url = (
        "https://huggingface.co/datasets/"
        f"{config.repo_id}/resolve/{quote(config.revision, safe='')}/{quote(config.archive_path, safe='/')}"
    )
    partial = archive_path.with_suffix(archive_path.suffix + ".partial")
    with httpx.stream("GET", url, follow_redirects=True, timeout=None) as response:
        response.raise_for_status()
        with partial.open("wb") as handle:
            for chunk in response.iter_bytes():
                handle.write(chunk)
    partial.replace(archive_path)
    return archive_path


def select_task_candidates(archive: Path, config: DatasetConfig) -> list[TaskCandidate]:
    candidates: list[TaskCandidate] = []
    requested_ids = set(config.task_ids)
    with tarfile.open(archive, "r:gz") as tar:
        for member in tar:
            if not member.isfile() or not member.name.endswith("/instruction.md"):
                continue
            parts = PurePosixPath(member.name).parts
            if len(parts) < 3:
                continue
            task_id = parts[-2]
            category = parts[-3]
            if config.category and category != config.category:
                continue
            if requested_ids and task_id not in requested_ids:
                continue
            member_dir = "/".join(parts[:-1])
            candidates.append(TaskCandidate(task_id=task_id, category=category, member_dir=member_dir))
            if config.task_limit and config.task_limit > 0 and not config.shuffle and not requested_ids and len(candidates) >= config.task_limit:
                break

    if config.shuffle:
        rng = random.Random(config.seed)
        rng.shuffle(candidates)
    if config.task_limit and config.task_limit > 0:
        candidates = candidates[: config.task_limit]
    return candidates


def prepare_tasks(config: DatasetConfig, run_config: RunConfig, run_dir: Path) -> list[TaskSpec]:
    archive = download_archive(config)
    candidates = select_task_candidates(archive, config)
    requests: list[_ExtractionRequest] = []
    index = 0
    rollouts_per_task = max(1, int(run_config.rollouts_per_task))
    for candidate in candidates:
        for rollout_index in range(1, rollouts_per_task + 1):
            index += 1
            requests.append(_ExtractionRequest(candidate=candidate, index=index, rollout_index=rollout_index))
    return _extract_task_batch(archive, requests, run_config, run_dir)


def extract_task(
    archive: Path,
    candidate: TaskCandidate,
    run_config: RunConfig,
    run_dir: Path,
    index: int,
    rollout_index: int = 1,
) -> TaskSpec:
    request = _ExtractionRequest(candidate=candidate, index=index, rollout_index=rollout_index)
    return _extract_task_batch(archive, [request], run_config, run_dir)[0]


def _extract_task_batch(
    archive: Path,
    requests: list[_ExtractionRequest],
    run_config: RunConfig,
    run_dir: Path,
) -> list[TaskSpec]:
    if not requests:
        return []

    contexts: list[_ExtractionContext] = []
    contexts_by_member_dir: dict[tuple[str, ...], list[_ExtractionContext]] = {}
    prefix_lengths: set[int] = set()
    for request in requests:
        context = _build_extraction_context(request, run_config, run_dir)
        contexts.append(context)
        member_parts = PurePosixPath(request.candidate.member_dir).parts
        contexts_by_member_dir.setdefault(member_parts, []).append(context)
        prefix_lengths.add(len(member_parts))

    sorted_prefix_lengths = sorted(prefix_lengths, reverse=True)
    with tarfile.open(archive, "r:gz") as tar:
        for member in tar:
            member_parts = PurePosixPath(member.name).parts
            matched_contexts: list[_ExtractionContext] = []
            rel_parts: tuple[str, ...] | None = None
            for prefix_len in sorted_prefix_lengths:
                contexts_for_prefix = contexts_by_member_dir.get(member_parts[:prefix_len])
                if contexts_for_prefix is not None:
                    matched_contexts = contexts_for_prefix
                    rel_parts = member_parts[prefix_len:]
                    break
            if not matched_contexts or rel_parts is None:
                continue
            if not rel_parts or rel_parts[0] == "solution":
                continue

            rel = safe_relative_path("/".join(rel_parts))
            if member.isdir():
                for context in matched_contexts:
                    (context.source_dir / rel).mkdir(parents=True, exist_ok=True)
                continue
            if not member.isfile():
                continue

            extracted = tar.extractfile(member)
            if extracted is None:
                continue
            data = extracted.read()
            for context in matched_contexts:
                dest = context.source_dir / rel
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_bytes(data)
                context.source_files.append(str(rel))

    return [_finalize_extracted_task(archive, context, run_config) for context in contexts]


def _build_extraction_context(request: _ExtractionRequest, run_config: RunConfig, run_dir: Path) -> _ExtractionContext:
    candidate = request.candidate
    rollout_index = request.rollout_index
    instance_id = candidate.task_id if rollout_index == 1 else f"{candidate.task_id}-r{rollout_index:03d}"
    task_slug = f"{request.index:04d}-{instance_id}"
    if run_config.workspace_root:
        workspace_root = Path(run_config.workspace_root)
        if not workspace_root.is_absolute():
            workspace_root = (run_dir / workspace_root).resolve()
        workspace_dir = workspace_root / run_dir.name / task_slug
    else:
        workspace_dir = run_dir / "workspaces" / task_slug
    source_dir = run_dir / "tasks" / task_slug
    source_dir.mkdir(parents=True, exist_ok=True)
    workspace_dir.mkdir(parents=True, exist_ok=True)
    return _ExtractionContext(
        request=request,
        instance_id=instance_id,
        source_dir=source_dir,
        workspace_dir=workspace_dir,
    )


def _finalize_extracted_task(archive: Path, context: _ExtractionContext, run_config: RunConfig) -> TaskSpec:
    candidate = context.request.candidate
    rollout_index = context.request.rollout_index
    skipped_dirs = ["solution"]

    instruction = (context.source_dir / "instruction.md").read_text(encoding="utf-8")
    task_toml = _read_task_toml(context.source_dir / "task.toml")
    decoded_environment_files = _prepare_workspace(context.source_dir, context.workspace_dir)
    prompt = run_config.prompt_template.format(
        task_id=candidate.task_id,
        instance_id=context.instance_id,
        rollout_index=rollout_index,
        category=candidate.category,
        instruction=instruction,
        generated_at=utc_now(),
    )
    return TaskSpec(
        task_id=candidate.task_id,
        instance_id=context.instance_id,
        rollout_index=rollout_index,
        category=candidate.category,
        archive_path=str(archive),
        archive_member_dir=candidate.member_dir,
        source_dir=context.source_dir,
        workspace_dir=context.workspace_dir,
        instruction=instruction,
        task_toml=task_toml,
        source_files=sorted(context.source_files),
        workspace_files=_list_files(context.workspace_dir),
        skipped_source_dirs=skipped_dirs,
        prompt=prompt,
        decoded_environment_files=decoded_environment_files,
    )


def _read_task_toml(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    return tomllib.loads(path.read_text(encoding="utf-8"))


def _prepare_workspace(source_dir: Path, workspace_dir: Path) -> list[str]:
    decoded_environment_files: list[str] = []
    env_files = source_dir / "environment" / "files"
    if env_files.exists():
        decoded_environment_files = _copy_environment_files(env_files, workspace_dir)
    task_meta = workspace_dir / ".task"
    task_meta.mkdir(parents=True, exist_ok=True)
    for name in ("instruction.md", "task.toml"):
        src = source_dir / name
        if src.exists():
            shutil.copy2(src, task_meta / name)
    for name in ("tests", "environment"):
        src = source_dir / name
        if src.exists():
            shutil.copytree(src, task_meta / name, dirs_exist_ok=True)
    return decoded_environment_files


def _copy_environment_files(source: Path, destination: Path) -> list[str]:
    decoded_files: list[str] = []
    for item in sorted(source.rglob("*")):
        rel = item.relative_to(source)
        target = destination / rel
        if item.is_dir():
            target.mkdir(parents=True, exist_ok=True)
            continue
        if not item.is_file():
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        data = item.read_bytes()
        decoded = _decode_base64_binary_file_if_needed(rel, data)
        if decoded is None:
            shutil.copy2(item, target)
        else:
            target.write_bytes(decoded)
            decoded_files.append(str(rel))
    return decoded_files


def _decode_base64_binary_file_if_needed(rel: Path, data: bytes) -> bytes | None:
    magic_checker = _magic_checker_for_path(rel)
    if magic_checker is None:
        return None
    try:
        text = data.decode("ascii")
    except UnicodeDecodeError:
        return None
    compact = "".join(text.split()).encode("ascii")
    if not compact:
        return None
    compact += b"=" * (-len(compact) % 4)
    try:
        decoded = base64.b64decode(compact, validate=True)
    except (binascii.Error, ValueError):
        return None
    if magic_checker(decoded):
        return decoded
    return None


def _magic_checker_for_path(path: Path):
    name = path.name.lower()
    suffix = path.suffix.lower()
    if name.endswith((".tar.gz", ".tgz", ".gz")):
        return lambda data: data.startswith(b"\x1f\x8b")
    if suffix == ".zip":
        return lambda data: data.startswith((b"PK\x03\x04", b"PK\x05\x06", b"PK\x07\x08"))
    if suffix == ".7z":
        return lambda data: data.startswith(b"7z\xbc\xaf\x27\x1c")
    if suffix == ".xz":
        return lambda data: data.startswith(b"\xfd7zXZ\x00")
    if suffix == ".bz2":
        return lambda data: data.startswith(b"BZh")
    if suffix == ".png":
        return lambda data: data.startswith(b"\x89PNG\r\n\x1a\n")
    if suffix in {".jpg", ".jpeg"}:
        return lambda data: data.startswith(b"\xff\xd8\xff")
    if suffix == ".pdf":
        return lambda data: data.startswith(b"%PDF")
    if suffix in {".sqlite", ".sqlite3", ".db"}:
        return lambda data: data.startswith(b"SQLite format 3\x00")
    if suffix == ".tar":
        return lambda data: len(data) > 262 and data[257:262] == b"ustar"
    return None


def _list_files(path: Path) -> list[str]:
    files: list[str] = []
    for item in sorted(path.rglob("*")):
        if item.is_file():
            rel = item.relative_to(path)
            try:
                digest = bytes_sha256(item.read_bytes())
            except OSError:
                digest = ""
            files.append(f"{rel} sha256:{digest}")
    return files
