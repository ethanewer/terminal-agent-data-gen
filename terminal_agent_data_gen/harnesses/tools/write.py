from __future__ import annotations

from pathlib import Path
from typing import Any

from .base import Tool, ToolDefinition, resolve_to_cwd


def create_write_tool(cwd: Path, spec: Tool) -> ToolDefinition:
    def execute(args: dict[str, Any]) -> dict[str, Any]:
        path = args["path"]
        content = args["content"]
        absolute_path = resolve_to_cwd(path, cwd)
        absolute_path.parent.mkdir(parents=True, exist_ok=True)
        absolute_path.write_text(content, encoding="utf-8")
        return {
            "content": [{"type": "text", "text": f"Successfully wrote {len(content)} bytes to {path}"}],
            "details": None,
        }

    return ToolDefinition(spec=spec, execute=execute)
