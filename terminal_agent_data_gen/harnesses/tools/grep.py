from __future__ import annotations

import json
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, ClassVar

from .base import (
    DEFAULT_MAX_BYTES,
    GREP_DEFAULT_LIMIT,
    GREP_MAX_LINE_LENGTH,
    Tool,
    ToolDefinition,
    format_size,
    resolve_to_cwd,
    truncate_head,
    truncate_line,
)


@dataclass
class Grep(Tool):
    default_name: ClassVar[str] = "grep"
    parameter_description_fields: ClassVar[dict[str, str]] = {
        "pattern": "pattern_description",
        "path": "path_description",
        "glob": "glob_description",
        "ignoreCase": "ignore_case_description",
        "literal": "literal_description",
        "context": "context_description",
        "limit": "limit_description",
    }

    pattern_description: str | None = None
    path_description: str | None = None
    glob_description: str | None = None
    ignore_case_description: str | None = None
    literal_description: str | None = None
    context_description: str | None = None
    limit_description: str | None = None

    def build(self, cwd: Path) -> ToolDefinition:
        return self.customize(create_grep_tool(cwd))


def create_grep_tool(cwd: Path) -> ToolDefinition:
    schema = {
        "type": "object",
        "required": ["pattern"],
        "properties": {
            "pattern": {"type": "string", "description": "Search pattern (regex or literal string)"},
            "path": {"type": "string", "description": "Directory or file to search (default: current directory)"},
            "glob": {"type": "string", "description": "Filter files by glob pattern, e.g. '*.ts' or '**/*.spec.ts'"},
            "ignoreCase": {"type": "boolean", "description": "Case-insensitive search (default: false)"},
            "literal": {"type": "boolean", "description": "Treat pattern as literal string instead of regex (default: false)"},
            "context": {"type": "number", "description": "Number of lines to show before and after each match (default: 0)"},
            "limit": {"type": "number", "description": "Maximum number of matches to return (default: 100)"},
        },
    }

    def execute(args: dict[str, Any]) -> dict[str, Any]:
        rg = shutil.which("rg")
        if not rg:
            raise RuntimeError("ripgrep (rg) is not available and could not be downloaded")
        pattern = args["pattern"]
        search_path = resolve_to_cwd(args.get("path") or ".", cwd)
        if not search_path.exists():
            raise FileNotFoundError(f"Path not found: {search_path}")
        is_directory = search_path.is_dir()
        context_value = int(args.get("context") or 0)
        limit = max(1, int(args.get("limit") or GREP_DEFAULT_LIMIT))
        command = [rg, "--json", "--line-number", "--color=never", "--hidden"]
        if args.get("ignoreCase"):
            command.append("--ignore-case")
        if args.get("literal"):
            command.append("--fixed-strings")
        if args.get("glob"):
            command.extend(["--glob", args["glob"]])
        command.extend([pattern, str(search_path)])
        proc = subprocess.run(command, cwd=cwd, capture_output=True, text=True)
        if proc.returncode not in (0, 1):
            raise RuntimeError(proc.stderr.strip() or f"ripgrep exited with code {proc.returncode}")
        matches = []
        for line in proc.stdout.splitlines():
            if len(matches) >= limit:
                break
            try:
                event = json.loads(line)
            except json.JSONDecodeError:
                continue
            if event.get("type") != "match":
                continue
            file_path = event.get("data", {}).get("path", {}).get("text")
            line_number = event.get("data", {}).get("line_number")
            line_text = event.get("data", {}).get("lines", {}).get("text")
            if file_path and isinstance(line_number, int):
                matches.append((Path(file_path), line_number, line_text))
        if not matches:
            return {"content": [{"type": "text", "text": "No matches found"}], "details": None}
        output_lines = []
        lines_truncated = False

        def format_path(file_path: Path) -> str:
            if is_directory:
                try:
                    return file_path.relative_to(search_path).as_posix()
                except ValueError:
                    pass
            return file_path.name

        for file_path, line_number, line_text in matches:
            if context_value == 0 and line_text is not None:
                sanitized = line_text.replace("\r\n", "\n").replace("\r", "").removesuffix("\n")
                truncated_text, was_truncated = truncate_line(sanitized)
                lines_truncated = lines_truncated or was_truncated
                output_lines.append(f"{format_path(file_path)}:{line_number}: {truncated_text}")
            else:
                try:
                    file_lines = file_path.read_text(encoding="utf-8", errors="replace").replace("\r\n", "\n").replace("\r", "\n").split("\n")
                except Exception:
                    output_lines.append(f"{format_path(file_path)}:{line_number}: (unable to read file)")
                    continue
                start = max(1, line_number - context_value) if context_value > 0 else line_number
                end = min(len(file_lines), line_number + context_value) if context_value > 0 else line_number
                for current in range(start, end + 1):
                    sanitized = (file_lines[current - 1] if current - 1 < len(file_lines) else "").replace("\r", "")
                    truncated_text, was_truncated = truncate_line(sanitized)
                    lines_truncated = lines_truncated or was_truncated
                    sep = ":" if current == line_number else "-"
                    output_lines.append(f"{format_path(file_path)}{sep}{current}{sep} {truncated_text}")
        truncation = truncate_head("\n".join(output_lines), {"maxLines": sys.maxsize})
        output = truncation["content"]
        details: dict[str, Any] = {}
        notices = []
        if len(matches) >= limit:
            notices.append(f"{limit} matches limit reached. Use limit={limit * 2} for more, or refine pattern")
            details["matchLimitReached"] = limit
        if truncation["truncated"]:
            notices.append(f"{format_size(DEFAULT_MAX_BYTES)} limit reached")
            details["truncation"] = truncation
        if lines_truncated:
            notices.append(f"Some lines truncated to {GREP_MAX_LINE_LENGTH} chars. Use read tool to see full lines")
            details["linesTruncated"] = True
        if notices:
            output += f"\n\n[{'. '.join(notices)}]"
        return {"content": [{"type": "text", "text": output}], "details": details or None}

    return ToolDefinition(
        name="grep",
        label="grep",
        description="Search file contents for a pattern. Returns matching lines with file paths and line numbers. Respects .gitignore. Output is truncated to 100 matches or 50KB (whichever is hit first). Long lines are truncated to 500 chars.",
        prompt_snippet="Search file contents for patterns (respects .gitignore)",
        parameters=schema,
        execute=execute,
    )
