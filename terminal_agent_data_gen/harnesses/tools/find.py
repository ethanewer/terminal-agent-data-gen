from __future__ import annotations

import fnmatch
import os
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, ClassVar

from .base import DEFAULT_MAX_BYTES, FIND_DEFAULT_LIMIT, Tool, ToolDefinition, format_size, resolve_to_cwd, truncate_head


@dataclass
class Find(Tool):
    default_name: ClassVar[str] = "find"
    parameter_description_fields: ClassVar[dict[str, str]] = {
        "pattern": "pattern_description",
        "path": "path_description",
        "limit": "limit_description",
    }

    pattern_description: str | None = None
    path_description: str | None = None
    limit_description: str | None = None

    def build(self, cwd: Path) -> ToolDefinition:
        return self.customize(create_find_tool(cwd))


def create_find_tool(cwd: Path) -> ToolDefinition:
    schema = {
        "type": "object",
        "required": ["pattern"],
        "properties": {
            "pattern": {"type": "string", "description": "Glob pattern to match files, e.g. '*.ts', '**/*.json', or 'src/**/*.spec.ts'"},
            "path": {"type": "string", "description": "Directory to search in (default: current directory)"},
            "limit": {"type": "number", "description": "Maximum number of results (default: 1000)"},
        },
    }

    def execute(args: dict[str, Any]) -> dict[str, Any]:
        pattern = args["pattern"]
        search_path = resolve_to_cwd(args.get("path") or ".", cwd)
        limit = int(args.get("limit") or FIND_DEFAULT_LIMIT)
        if not search_path.exists():
            raise FileNotFoundError(f"Path not found: {search_path}")
        fd = shutil.which("fd")
        if fd:
            command = [fd, "--glob", "--color=never", "--hidden", "--no-require-git", "--max-results", str(limit)]
            effective_pattern = pattern
            if "/" in pattern:
                command.append("--full-path")
                if not pattern.startswith("/") and not pattern.startswith("**/") and pattern != "**":
                    effective_pattern = f"**/{pattern}"
            command.extend([effective_pattern, str(search_path)])
            proc = subprocess.run(command, cwd=cwd, capture_output=True, text=True)
            if proc.returncode != 0 and not proc.stdout:
                raise RuntimeError(proc.stderr.strip() or f"fd exited with code {proc.returncode}")
            raw_lines = [line for line in proc.stdout.splitlines() if line.strip()]
        else:
            raw_lines = []
            for path in search_path.rglob("*"):
                if len(raw_lines) >= limit:
                    break
                rel = path.relative_to(search_path).as_posix()
                if fnmatch.fnmatch(rel, pattern) or fnmatch.fnmatch(path.name, pattern):
                    raw_lines.append(str(path) + ("/" if path.is_dir() else ""))
        if not raw_lines:
            return {"content": [{"type": "text", "text": "No files found matching pattern"}], "details": None}
        relativized = []
        for raw_line in raw_lines:
            line = raw_line.rstrip("\r").strip()
            if not line:
                continue
            had_trailing_slash = line.endswith("/") or line.endswith("\\")
            candidate = Path(line)
            try:
                relative_path = candidate.relative_to(search_path).as_posix()
            except ValueError:
                relative_path = os.path.relpath(line.rstrip("/\\"), search_path).replace(os.sep, "/")
            if had_trailing_slash and not relative_path.endswith("/"):
                relative_path += "/"
            relativized.append(relative_path)
        truncation = truncate_head("\n".join(relativized), {"maxLines": sys.maxsize})
        output = truncation["content"]
        details: dict[str, Any] = {}
        notices = []
        if len(relativized) >= limit:
            notices.append(f"{limit} results limit reached. Use limit={limit * 2} for more, or refine pattern")
            details["resultLimitReached"] = limit
        if truncation["truncated"]:
            notices.append(f"{format_size(DEFAULT_MAX_BYTES)} limit reached")
            details["truncation"] = truncation
        if notices:
            output += f"\n\n[{'. '.join(notices)}]"
        return {"content": [{"type": "text", "text": output}], "details": details or None}

    return ToolDefinition(
        name="find",
        label="find",
        description="Search for files by glob pattern. Returns matching file paths relative to the search directory. Respects .gitignore. Output is truncated to 1000 results or 50KB (whichever is hit first).",
        prompt_snippet="Find files by glob pattern (respects .gitignore)",
        parameters=schema,
        execute=execute,
    )
