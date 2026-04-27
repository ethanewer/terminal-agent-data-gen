from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, ClassVar

from .base import Tool, ToolDefinition, resolve_to_cwd


@dataclass
class Write(Tool):
    default_name: ClassVar[str] = "write"
    parameter_description_fields: ClassVar[dict[str, str]] = {
        "path": "path_description",
        "content": "content_description",
    }

    path_description: str | None = None
    content_description: str | None = None

    def build(self, cwd: Path) -> ToolDefinition:
        return self.customize(create_write_tool(cwd))


def create_write_tool(cwd: Path) -> ToolDefinition:
    schema = {
        "type": "object",
        "required": ["path", "content"],
        "properties": {
            "path": {"type": "string", "description": "Path to the file to write (relative or absolute)"},
            "content": {"type": "string", "description": "Content to write to the file"},
        },
    }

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

    return ToolDefinition(
        name="write",
        label="write",
        description="Write content to a file. Creates the file if it doesn't exist, overwrites if it does. Automatically creates parent directories.",
        prompt_snippet="Create or overwrite files",
        prompt_guidelines=["Use write only for new files or complete rewrites."],
        parameters=schema,
        execute=execute,
    )
