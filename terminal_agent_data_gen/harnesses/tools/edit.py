from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, ClassVar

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


@dataclass
class Edit(Tool):
    default_name: ClassVar[str] = "edit"
    parameter_description_fields: ClassVar[dict[str, str]] = {
        "path": "path_description",
        "edits": "edits_description",
        "edits.oldText": "old_text_description",
        "edits.newText": "new_text_description",
    }

    path_description: str | None = None
    edits_description: str | None = None
    old_text_description: str | None = None
    new_text_description: str | None = None

    def build(self, cwd: Path) -> ToolDefinition:
        return self.customize(create_edit_tool(cwd))


def create_edit_tool(cwd: Path) -> ToolDefinition:
    schema = {
        "type": "object",
        "required": ["path", "edits"],
        "properties": {
            "path": {"type": "string", "description": "Path to the file to edit (relative or absolute)"},
            "edits": {
                "type": "array",
                "items": {
                    "type": "object",
                    "required": ["oldText", "newText"],
                    "properties": {
                        "oldText": {
                            "type": "string",
                            "description": (
                                "Exact text for one targeted replacement. It must be unique in the original file "
                                "and must not overlap with any other edits[].oldText in the same call."
                            ),
                        },
                        "newText": {"type": "string", "description": "Replacement text for this targeted edit."},
                    },
                    "additionalProperties": False,
                },
                "description": (
                    "One or more targeted replacements. Each edit is matched against the original file, not "
                    "incrementally. Do not include overlapping or nested edits. If two changes touch the same "
                    "block or nearby lines, merge them into one edit instead."
                ),
            },
        },
        "additionalProperties": False,
    }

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

    return ToolDefinition(
        name="edit",
        label="edit",
        description=(
            "Edit a single file using exact text replacement. Every edits[].oldText must match a unique, "
            "non-overlapping region of the original file. If two changes affect the same block or nearby "
            "lines, merge them into one edit instead of emitting overlapping edits. Do not include large "
            "unchanged regions just to connect distant changes."
        ),
        prompt_snippet="Make precise file edits with exact text replacement, including multiple disjoint edits in one call",
        prompt_guidelines=[
            "Use edit for precise changes (edits[].oldText must match exactly)",
            "When changing multiple separate locations in one file, use one edit call with multiple entries in edits[] instead of multiple edit calls",
            "Each edits[].oldText is matched against the original file, not after earlier edits are applied. Do not emit overlapping or nested edits. Merge nearby changes into one edit.",
            "Keep edits[].oldText as small as possible while still being unique in the file. Do not pad with large unchanged regions.",
        ],
        parameters=schema,
        execute=execute,
        prepare_arguments=prepare_edit_arguments,
    )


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
