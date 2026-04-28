from __future__ import annotations

from pathlib import Path
from typing import Any

from .base import Tool, ToolDefinition


VALID_STATUSES = {"pending", "in_progress", "completed"}


def create_update_plan_tool(_cwd: Path, spec: Tool) -> ToolDefinition:
    def execute(args: dict[str, Any]) -> dict[str, Any]:
        explanation = args.get("explanation")
        plan = args["plan"]
        normalized_plan = []
        in_progress_count = 0
        counts = {status: 0 for status in sorted(VALID_STATUSES)}
        for index, item in enumerate(plan):
            step = item["step"].strip()
            status = item["status"]
            if not step:
                raise ValueError(f"plan.{index}.step must be a non-empty string")
            if status not in VALID_STATUSES:
                raise ValueError(f"plan.{index}.status must be one of: completed, in_progress, pending")
            if status == "in_progress":
                in_progress_count += 1
            counts[status] += 1
            normalized_plan.append({"step": step, "status": status})
        if in_progress_count > 1:
            raise ValueError("At most one plan item can be in_progress at a time")

        details: dict[str, Any] = {"plan": normalized_plan, "counts": counts}
        if explanation is not None:
            details["explanation"] = explanation
        return {"content": [{"type": "text", "text": "Plan updated"}], "details": details}

    return ToolDefinition(spec=spec, execute=execute)
