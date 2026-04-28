from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .base import (
    Tool,
    ToolDefinition,
    apply_edits_to_normalized_content,
    detect_line_ending,
    generate_diff_string,
    normalize_to_lf,
    resolve_to_cwd,
    restore_line_endings,
    strip_bom,
)


def create_edit_tool(cwd: Path, spec: Tool) -> ToolDefinition:
    def execute(args: dict[str, Any]) -> dict[str, Any]:
        path = args["path"]
        edits = args["edits"]
        if not isinstance(edits, list) or not edits:
            raise ValueError("Edit tool input is invalid. edits must contain at least one replacement.")
        absolute_path = resolve_to_cwd(path, cwd)
        if not absolute_path.exists():
            raise FileNotFoundError(f"File not found: {path}")
        raw_content = absolute_path.read_text(encoding="utf-8", errors="replace")
        bom, content = strip_bom(raw_content)
        original_ending = detect_line_ending(content)
        normalized_content = normalize_to_lf(content)
        base_content, new_content = apply_edits_to_normalized_content(normalized_content, edits, path)
        absolute_path.write_text(bom + restore_line_endings(new_content, original_ending), encoding="utf-8")
        diff_result = generate_diff_string(base_content, new_content)
        return {
            "content": [{"type": "text", "text": f"Successfully replaced {len(edits)} block(s) in {path}."}],
            "details": diff_result,
        }

    return ToolDefinition(spec=spec, execute=execute, prepare_arguments=prepare_edit_arguments)


def prepare_edit_arguments(input_args: dict[str, Any]) -> dict[str, Any]:
    if not isinstance(input_args, dict):
        return input_args
    args = dict(input_args)
    if isinstance(args.get("edits"), str):
        try:
            parsed = json.loads(args["edits"])
            if isinstance(parsed, list):
                args["edits"] = parsed
        except Exception:
            pass
    if isinstance(args.get("oldText"), str) and isinstance(args.get("newText"), str):
        edits = list(args.get("edits") or [])
        edits.append({"oldText": args["oldText"], "newText": args["newText"]})
        args.pop("oldText", None)
        args.pop("newText", None)
        args["edits"] = edits
    return args
