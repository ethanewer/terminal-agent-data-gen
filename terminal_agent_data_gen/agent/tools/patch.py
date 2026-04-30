from __future__ import annotations

import shlex
import shutil
import signal
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .base import Tool, ToolDefinition, generate_diff_string, resolve_to_cwd, terminate_process_group


def create_shell_dir_tool(cwd: Path, spec: Tool) -> ToolDefinition:
    def execute(args: dict[str, Any]) -> dict[str, Any]:
        directory = args.get("directory") or "."
        workdir = resolve_to_cwd(str(directory), cwd)
        if not workdir.exists() or not workdir.is_dir():
            raise FileNotFoundError(f"Directory not found: {directory}")
        command = args["command"]
        timeout = args.get("timeout")
        shell = "/bin/bash" if Path("/bin/bash").exists() else (shutil.which("bash") or "sh")
        process = subprocess.Popen(
            [shell, "-c", command],
            cwd=workdir,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            stdin=subprocess.DEVNULL,
            start_new_session=True,
        )
        try:
            output_bytes, _ = process.communicate(timeout=float(timeout) if timeout else None)
            timed_out = False
        except subprocess.TimeoutExpired:
            terminate_process_group(process, signal.SIGTERM)
            try:
                output_bytes, _ = process.communicate(timeout=5)
            except subprocess.TimeoutExpired:
                terminate_process_group(process, signal.SIGKILL)
                output_bytes, _ = process.communicate(timeout=5)
            timed_out = True
        output = output_bytes.decode("utf-8", errors="replace")
        if timed_out:
            if output:
                output += "\n\n"
            output += f"Command timed out after {timeout} seconds"
            raise RuntimeError(output)
        if process.returncode not in (0, None):
            if output:
                output += "\n\n"
            output += f"Command exited with code {process.returncode}"
            raise RuntimeError(output)
        text = output or "(no output)"
        return {
            "content": [{"type": "text", "text": text}],
            "details": {"directory": str(workdir), "description": args.get("description")},
        }

    return ToolDefinition(spec=spec, execute=execute)


def create_replace_tool(cwd: Path, spec: Tool) -> ToolDefinition:
    def execute(args: dict[str, Any]) -> dict[str, Any]:
        path = args["file_path"]
        old_string = args["old_string"]
        new_string = args["new_string"]
        expected = int(args.get("expected_replacements") or 1)
        absolute_path = resolve_to_cwd(path, cwd)
        if old_string == "":
            if absolute_path.exists():
                raise FileExistsError(f"File already exists: {path}")
            absolute_path.parent.mkdir(parents=True, exist_ok=True)
            absolute_path.write_text(new_string, encoding="utf-8")
            return {"content": [{"type": "text", "text": f"Successfully created {path}"}], "details": {}}
        if not absolute_path.exists():
            raise FileNotFoundError(f"File not found: {path}")
        original = absolute_path.read_text(encoding="utf-8", errors="replace")
        count = original.count(old_string)
        if count != expected:
            raise ValueError(f"Expected {expected} replacement(s) in {path}, found {count}.")
        updated = original.replace(old_string, new_string, expected)
        absolute_path.write_text(updated, encoding="utf-8")
        return {
            "content": [{"type": "text", "text": f"Successfully replaced {expected} occurrence(s) in {path}."}],
            "details": generate_diff_string(original, updated),
        }

    return ToolDefinition(spec=spec, execute=execute)


@dataclass
class _PatchOperation:
    action: str
    path: str
    move_to: str | None = None
    lines: list[str] | None = None
    hunks: list[list[str]] | None = None


def create_apply_patch_tool(cwd: Path, spec: Tool) -> ToolDefinition:
    def execute(args: dict[str, Any]) -> dict[str, Any]:
        patch = args["patch"]
        operations = _parse_patch(patch)
        summaries = []
        details: dict[str, Any] = {"operations": []}
        for operation in operations:
            summary, operation_details = _apply_operation(cwd, operation)
            summaries.append(summary)
            details["operations"].append(operation_details)
        return {"content": [{"type": "text", "text": "\n".join(summaries)}], "details": details}

    return ToolDefinition(spec=spec, execute=execute)


def _parse_patch(patch: str) -> list[_PatchOperation]:
    lines = patch.splitlines()
    if not lines or lines[0] != "*** Begin Patch":
        raise ValueError("Patch must start with *** Begin Patch")
    if lines[-1] != "*** End Patch":
        raise ValueError("Patch must end with *** End Patch")
    operations: list[_PatchOperation] = []
    index = 1
    while index < len(lines) - 1:
        header = lines[index]
        if header.startswith("*** Add File: "):
            path = header.removeprefix("*** Add File: ")
            index += 1
            body: list[str] = []
            while index < len(lines) - 1 and not lines[index].startswith("*** "):
                if not lines[index].startswith("+"):
                    raise ValueError(f"Add File body lines must start with +: {lines[index]}")
                body.append(lines[index][1:])
                index += 1
            operations.append(_PatchOperation("add", path, lines=body))
            continue
        if header.startswith("*** Delete File: "):
            path = header.removeprefix("*** Delete File: ")
            operations.append(_PatchOperation("delete", path, lines=[]))
            index += 1
            continue
        if header.startswith("*** Update File: "):
            path = header.removeprefix("*** Update File: ")
            index += 1
            move_to = None
            hunks: list[list[str]] = []
            body: list[str] = []
            if index < len(lines) - 1 and lines[index].startswith("*** Move to: "):
                move_to = lines[index].removeprefix("*** Move to: ")
                index += 1
            while index < len(lines) - 1 and not lines[index].startswith("*** "):
                if lines[index].startswith("@@"):
                    if body:
                        hunks.append(body)
                        body = []
                    index += 1
                    continue
                if not lines[index] or lines[index][0] not in {" ", "-", "+"}:
                    raise ValueError(f"Update hunk lines must start with space, -, or +: {lines[index]}")
                body.append(lines[index])
                index += 1
            if body:
                hunks.append(body)
            operations.append(_PatchOperation("update", path, move_to=move_to, hunks=hunks))
            continue
        raise ValueError(f"Unknown patch header: {header}")
    if not operations:
        raise ValueError("Patch contains no operations")
    return operations


def _apply_operation(cwd: Path, operation: _PatchOperation) -> tuple[str, dict[str, Any]]:
    path = resolve_to_cwd(operation.path, cwd)
    if operation.action == "add":
        if path.exists():
            raise FileExistsError(f"File already exists: {operation.path}")
        path.parent.mkdir(parents=True, exist_ok=True)
        content = "\n".join(operation.lines or [])
        if operation.lines:
            content += "\n"
        path.write_text(content, encoding="utf-8")
        return f"Added {operation.path}", {"action": "add", "path": operation.path}
    if operation.action == "delete":
        if not path.exists():
            raise FileNotFoundError(f"File not found: {operation.path}")
        path.unlink()
        return f"Deleted {operation.path}", {"action": "delete", "path": operation.path}
    if operation.action != "update":
        raise ValueError(f"Unknown patch action: {operation.action}")
    if not path.exists():
        raise FileNotFoundError(f"File not found: {operation.path}")
    original = path.read_text(encoding="utf-8", errors="replace")
    updated = _apply_update_hunks(original, operation.hunks or [], operation.path)
    target = resolve_to_cwd(operation.move_to, cwd) if operation.move_to else path
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(updated, encoding="utf-8")
    if operation.move_to and target != path:
        path.unlink()
    action = "Moved" if operation.move_to else "Updated"
    target_label = f"{operation.path} -> {operation.move_to}" if operation.move_to else operation.path
    return f"{action} {target_label}", {
        "action": "update",
        "path": operation.path,
        "moveTo": operation.move_to,
        "diff": generate_diff_string(original, updated),
    }


def _apply_update_hunks(content: str, hunks: list[list[str]], path: str) -> str:
    if not hunks:
        return content
    updated = content
    for hunk in hunks:
        updated = _apply_update_lines(updated, hunk, path)
    return updated


def _apply_update_lines(content: str, patch_lines: list[str], path: str) -> str:
    old_parts = []
    new_parts = []
    for line in patch_lines:
        marker = line[0]
        text = line[1:]
        if marker in {" ", "-"}:
            old_parts.append(text)
        if marker in {" ", "+"}:
            new_parts.append(text)
    old_text = "\n".join(old_parts)
    new_text = "\n".join(new_parts)
    if content.endswith("\n") and old_text and not old_text.endswith("\n"):
        old_text += "\n"
        new_text += "\n"
    count = content.count(old_text)
    if count != 1:
        quoted = shlex.quote(old_text[:80])
        raise ValueError(f"Patch hunk for {path} must match exactly once; found {count}: {quoted}")
    return content.replace(old_text, new_text, 1)
