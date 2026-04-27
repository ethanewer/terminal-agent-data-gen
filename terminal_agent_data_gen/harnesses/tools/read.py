from __future__ import annotations

import base64
from dataclasses import dataclass
from pathlib import Path
from typing import Any, ClassVar

from .base import (
    DEFAULT_MAX_BYTES,
    Tool,
    ToolDefinition,
    byte_len,
    detect_supported_image_mime_type,
    format_size,
    resolve_read_path,
    truncate_head,
)


@dataclass
class Read(Tool):
    default_name: ClassVar[str] = "read"
    parameter_description_fields: ClassVar[dict[str, str]] = {
        "path": "path_description",
        "offset": "offset_description",
        "limit": "limit_description",
    }

    path_description: str | None = None
    offset_description: str | None = None
    limit_description: str | None = None

    def build(self, cwd: Path) -> ToolDefinition:
        return self.customize(create_read_tool(cwd))


def create_read_tool(cwd: Path) -> ToolDefinition:
    schema = {
        "type": "object",
        "required": ["path"],
        "properties": {
            "path": {"type": "string", "description": "Path to the file to read (relative or absolute)"},
            "offset": {"type": "number", "description": "Line number to start reading from (1-indexed)"},
            "limit": {"type": "number", "description": "Maximum number of lines to read"},
        },
    }

    def execute(args: dict[str, Any]) -> dict[str, Any]:
        path = args["path"]
        offset = args.get("offset")
        limit = args.get("limit")
        absolute_path = resolve_read_path(str(path), cwd)
        if not absolute_path.exists():
            raise FileNotFoundError(f"[Errno 2] No such file or directory: '{absolute_path}'")
        if absolute_path.is_dir():
            raise IsADirectoryError(f"[Errno 21] Is a directory: '{absolute_path}'")
        mime = detect_supported_image_mime_type(absolute_path)
        if mime:
            data = base64.b64encode(absolute_path.read_bytes()).decode("ascii")
            text = f"Read image file [{mime}]\n[Current model does not support images. The image will be omitted from this request.]"
            return {"content": [{"type": "text", "text": text}, {"type": "image", "data": data, "mimeType": mime}], "details": None}
        text_content = absolute_path.read_bytes().decode("utf-8", errors="replace")
        all_lines = text_content.split("\n")
        start_line = max(0, int(offset) - 1) if offset is not None else 0
        start_line_display = start_line + 1
        if start_line >= len(all_lines):
            raise ValueError(f"Offset {offset} is beyond end of file ({len(all_lines)} lines total)")
        user_limited_lines = None
        if limit is not None:
            end_line = min(start_line + int(limit), len(all_lines))
            selected_content = "\n".join(all_lines[start_line:end_line])
            user_limited_lines = end_line - start_line
        else:
            selected_content = "\n".join(all_lines[start_line:])
        truncation = truncate_head(selected_content)
        details = None
        if truncation["firstLineExceedsLimit"]:
            first_line_size = format_size(byte_len(all_lines[start_line]))
            output_text = (
                f"[Line {start_line_display} is {first_line_size}, exceeds {format_size(DEFAULT_MAX_BYTES)} limit. "
                f"Use bash: sed -n '{start_line_display}p' {path} | head -c {DEFAULT_MAX_BYTES}]"
            )
            details = {"truncation": truncation}
        elif truncation["truncated"]:
            end_line_display = start_line_display + truncation["outputLines"] - 1
            next_offset = end_line_display + 1
            output_text = truncation["content"]
            if truncation["truncatedBy"] == "lines":
                output_text += f"\n\n[Showing lines {start_line_display}-{end_line_display} of {len(all_lines)}. Use offset={next_offset} to continue.]"
            else:
                output_text += (
                    f"\n\n[Showing lines {start_line_display}-{end_line_display} of {len(all_lines)} "
                    f"({format_size(DEFAULT_MAX_BYTES)} limit). Use offset={next_offset} to continue.]"
                )
            details = {"truncation": truncation}
        elif user_limited_lines is not None and start_line + user_limited_lines < len(all_lines):
            remaining = len(all_lines) - (start_line + user_limited_lines)
            next_offset = start_line + user_limited_lines + 1
            output_text = f"{truncation['content']}\n\n[{remaining} more lines in file. Use offset={next_offset} to continue.]"
        else:
            output_text = truncation["content"]
        return {"content": [{"type": "text", "text": output_text}], "details": details}

    return ToolDefinition(
        name="read",
        label="read",
        description=(
            "Read the contents of a file. Supports text files and images (jpg, png, gif, webp). "
            "Images are sent as attachments. For text files, output is truncated to 2000 lines or "
            "50KB (whichever is hit first). Use offset/limit for large files. When you need the "
            "full file, continue with offset until complete."
        ),
        prompt_snippet="Read file contents",
        prompt_guidelines=["Use read to examine files instead of cat or sed."],
        parameters=schema,
        execute=execute,
    )
