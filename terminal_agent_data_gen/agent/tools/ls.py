from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any

from .base import DEFAULT_MAX_BYTES, LS_DEFAULT_LIMIT, Tool, ToolDefinition, format_size, resolve_to_cwd, truncate_head


def create_ls_tool(cwd: Path, spec: Tool) -> ToolDefinition:
    def execute(args: dict[str, Any]) -> dict[str, Any]:
        raw_path = args.get("path") or "."
        limit = int(args.get("limit") or LS_DEFAULT_LIMIT)
        dir_path = resolve_to_cwd(raw_path, cwd)
        if not dir_path.exists():
            raise FileNotFoundError(f"Path not found: {dir_path}")
        if not dir_path.is_dir():
            raise NotADirectoryError(f"Not a directory: {dir_path}")
        entries = sorted(os.listdir(dir_path), key=lambda value: value.lower())
        results = []
        entry_limit_reached = False
        for entry in entries:
            if len(results) >= limit:
                entry_limit_reached = True
                break
            full_path = dir_path / entry
            suffix = "/" if full_path.is_dir() else ""
            results.append(entry + suffix)
        if not results:
            return {"content": [{"type": "text", "text": "(empty directory)"}], "details": None}
        truncation = truncate_head("\n".join(results), {"maxLines": sys.maxsize})
        output = truncation["content"]
        details: dict[str, Any] = {}
        notices = []
        if entry_limit_reached:
            notices.append(f"{limit} entries limit reached. Use limit={limit * 2} for more")
            details["entryLimitReached"] = limit
        if truncation["truncated"]:
            notices.append(f"{format_size(DEFAULT_MAX_BYTES)} limit reached")
            details["truncation"] = truncation
        if notices:
            output += f"\n\n[{'. '.join(notices)}]"
        return {"content": [{"type": "text", "text": output}], "details": details or None}

    return ToolDefinition(spec=spec, execute=execute)
