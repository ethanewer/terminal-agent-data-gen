from __future__ import annotations

import os
import signal
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any, ClassVar

from .base import (
    DEFAULT_MAX_BYTES,
    Tool,
    ToolDefinition,
    byte_len,
    format_size,
    temp_agent_output_path,
    terminate_process_group,
    truncate_tail,
)


@dataclass
class Bash(Tool):
    default_name: ClassVar[str] = "bash"
    parameter_description_fields: ClassVar[dict[str, str]] = {
        "command": "command_description",
        "timeout": "timeout_description",
    }

    command_description: str | None = None
    timeout_description: str | None = None

    def build(self, cwd: Path) -> ToolDefinition:
        return self.customize(create_bash_tool(cwd))


def create_bash_tool(cwd: Path) -> ToolDefinition:
    schema = {
        "type": "object",
        "required": ["command"],
        "properties": {
            "command": {"type": "string", "description": "Bash command to execute"},
            "timeout": {"type": "number", "description": "Timeout in seconds (optional, no default timeout)"},
        },
    }

    def execute(args: dict[str, Any]) -> dict[str, Any]:
        command = args["command"]
        timeout = args.get("timeout")
        if not cwd.exists():
            raise RuntimeError(f"Working directory does not exist: {cwd}\nCannot execute bash commands.")
        shell = "/bin/bash" if Path("/bin/bash").exists() else (shutil.which("bash") or "sh")
        process = subprocess.Popen(
            [shell, "-c", command],
            cwd=cwd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            stdin=subprocess.DEVNULL,
            start_new_session=True,
            env=os.environ.copy(),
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
            output += f"Command timed out after {int(timeout) if timeout == int(timeout) else timeout} seconds"
            raise RuntimeError(output)
        truncation = truncate_tail(output)
        full_output_path = None
        output_text = truncation["content"] or "(no output)"
        details = None
        if truncation["truncated"]:
            full_output_path = temp_agent_output_path()
            Path(full_output_path).write_text(output, encoding="utf-8", errors="replace")
            details = {"truncation": truncation, "fullOutputPath": full_output_path}
            start_line = truncation["totalLines"] - truncation["outputLines"] + 1
            end_line = truncation["totalLines"]
            if truncation["lastLinePartial"]:
                last_line_size = format_size(byte_len(output.split("\n")[-1] if output else ""))
                output_text += (
                    f"\n\n[Showing last {format_size(truncation['outputBytes'])} of line {end_line} "
                    f"(line is {last_line_size}). Full output: {full_output_path}]"
                )
            elif truncation["truncatedBy"] == "lines":
                output_text += f"\n\n[Showing lines {start_line}-{end_line} of {truncation['totalLines']}. Full output: {full_output_path}]"
            else:
                output_text += (
                    f"\n\n[Showing lines {start_line}-{end_line} of {truncation['totalLines']} "
                    f"({format_size(DEFAULT_MAX_BYTES)} limit). Full output: {full_output_path}]"
                )
        if process.returncode not in (0, None):
            output_text += f"\n\nCommand exited with code {process.returncode}"
            raise RuntimeError(output_text)
        return {"content": [{"type": "text", "text": output_text}], "details": details}

    return ToolDefinition(
        name="bash",
        label="bash",
        description=(
            "Execute a bash command in the current working directory. Returns stdout and stderr. "
            "Output is truncated to last 2000 lines or 50KB (whichever is hit first). If truncated, "
            "full output is saved to a temp file. Optionally provide a timeout in seconds."
        ),
        prompt_snippet="Execute bash commands (ls, grep, find, etc.)",
        parameters=schema,
        execute=execute,
    )
