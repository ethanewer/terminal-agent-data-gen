from __future__ import annotations

import argparse
import concurrent.futures
import fnmatch
import json
import re
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from terminal_agent_data_gen.agent.agent import Agent
from terminal_agent_data_gen.config import AppConfig
from terminal_agent_data_gen.dataset import TaskSpec
from terminal_agent_data_gen.recorder import RecorderProxy, RecorderStore
from terminal_agent_data_gen.runner import _build_harness
from terminal_agent_data_gen.util import load_dotenv, utc_now, write_json


REPO_ROOT = Path(__file__).resolve().parents[2]
AGENT_ROOT = REPO_ROOT / "terminal_agent_data_gen" / "agent" / "agents"
FUNCTION_NAME_RE = re.compile(r"^[a-zA-Z0-9_-]{1,64}$")
EXPECTED_TOOL_SCHEMAS = {
    "read": {"required": {"path"}, "properties": {"path", "offset", "limit"}},
    "bash": {"required": {"command"}, "properties": {"command", "timeout"}},
    "shell_dir": {"required": {"command"}, "properties": {"command", "description", "directory", "timeout"}},
    "edit": {"required": {"path", "edits"}, "properties": {"path", "edits"}},
    "replace": {"required": {"file_path", "old_string", "new_string"}, "properties": {"file_path", "old_string", "new_string", "expected_replacements"}},
    "apply_patch": {"required": {"patch"}, "properties": {"patch"}},
    "write": {"required": {"path", "content"}, "properties": {"path", "content"}},
    "grep": {"required": {"pattern"}, "properties": {"pattern", "path", "glob", "ignoreCase", "literal", "context", "limit"}},
    "find": {"required": {"pattern"}, "properties": {"pattern", "path", "limit"}},
    "ls": {"required": set(), "properties": {"path", "limit"}},
    "update_plan": {"required": {"plan"}, "properties": {"explanation", "plan"}},
}
READ_ONLY_FILE_KINDS = {"read", "grep", "find", "ls"}
MUTATION_TERMS_RE = re.compile(
    r"\b(write|writes|wrote|written|edit|edits|editing|replace|replaces|modify|modifies|"
    r"change|changes|alter|alters|create|creates|delete|deletes|remove|removes|rename|renames|"
    r"overwrite|overwrites|append|appends|insert|inserts|patch|patches)\b",
    re.IGNORECASE,
)
EXECUTION_TERMS_RE = re.compile(r"\b(run|runs|execute|executes|shell|bash|command|terminal)\b", re.IGNORECASE)
REGEX_TERMS_RE = re.compile(r"\b(regex|regular expression|pattern replacement|pattern-based replacement)\b", re.IGNORECASE)
LINE_EDIT_TERMS_RE = re.compile(r"\b(line number|line range|line-based|linewise|line-wise)\b", re.IGNORECASE)
APPEND_TERMS_RE = re.compile(r"\b(append|appends|append-only|insert at end|save at the end|add to the end)\b", re.IGNORECASE)
CREATE_TERMS_RE = re.compile(r"\b(create|creates|new file|missing file)\b", re.IGNORECASE)
DIRECTORY_SELECTION_RE = re.compile(
    r"\b(optional|specified|provided|chosen|different|target|workspace-relative)\s+"
    r"(working\s+)?directory\b|\bdirectory\s+(argument|parameter)\b",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class AgentPath:
    name: str
    path: str
    kind: str


def discover_agent_paths(include_terminus: bool = True) -> list[AgentPath]:
    paths = [
        AgentPath("default", "terminal_agent_data_gen/agent/agents/default.py", "function"),
        AgentPath("bash_only", "terminal_agent_data_gen/agent/agents/bash_only.py", "function"),
    ]
    diverse_dir = AGENT_ROOT / "diverse"
    for path in sorted(diverse_dir.glob("*.py")):
        if path.name in {"__init__.py", "surfaces.py"}:
            continue
        paths.append(AgentPath(f"diverse/{path.stem}", str(path.relative_to(REPO_ROOT)), "function"))
    if include_terminus:
        paths.append(AgentPath("terminus_2", "terminal_agent_data_gen/agent/agents/terminus_2/__init__.py", "terminus"))
    return paths


def filter_agent_paths(paths: list[AgentPath], patterns: list[str] | None) -> list[AgentPath]:
    if not patterns:
        return paths
    selected = []
    for agent_path in paths:
        if any(
            pattern == agent_path.name
            or pattern == agent_path.path
            or fnmatch.fnmatch(agent_path.name, pattern)
            or fnmatch.fnmatch(agent_path.path, pattern)
            for pattern in patterns
        ):
            selected.append(agent_path)
    return selected


def inspect_agents(
    output_dir: Path,
    include_terminus: bool = True,
    agent_filters: list[str] | None = None,
) -> dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    config = AppConfig.defaults()
    workspace = output_dir / "_inspection_workspace"
    workspace.mkdir(parents=True, exist_ok=True)
    task = make_task(workspace, "inspection", "Inspect metadata only.")
    records = []
    issue_count = 0
    for agent_path in filter_agent_paths(discover_agent_paths(include_terminus), agent_filters):
        config.agent.path = agent_path.path
        config.agent.extra_args = ["--max-turns", "1"] if agent_path.kind == "terminus" else []
        harness = _build_harness(config)
        try:
            metadata = harness.rollout_metadata(
                task,
                config,
                output_dir / "_inspection_rollout" / agent_path.name.replace("/", "__"),
            )
            issues = inspect_agent_metadata(agent_path, metadata)
        except Exception as exc:
            metadata = {}
            issues = [{"severity": "error", "message": f"metadata failed: {exc!r}"}]
        issue_count += len(issues)
        records.append(
            {
                "name": agent_path.name,
                "path": agent_path.path,
                "kind": agent_path.kind,
                "tool_names": metadata.get("tool_names_resolved", []),
                "issues": issues,
                "system_prompt_chars": len(
                    metadata.get("system_prompt_resolved") or metadata.get("prompt_resolved_preview") or ""
                ),
            }
        )
    report = {
        "generated_at": utc_now(),
        "agent_count": len(records),
        "issue_count": issue_count,
        "records": records,
    }
    write_json(output_dir / "inspection.json", report)
    return report


def inspect_agent_metadata(agent_path: AgentPath, metadata: dict[str, Any]) -> list[dict[str, str]]:
    issues: list[dict[str, str]] = []
    prompt_text = metadata.get("system_prompt_resolved") or metadata.get("prompt_resolved_preview") or ""
    if "{cwd}" in prompt_text or "{instruction}" in prompt_text or "{terminal_state}" in prompt_text:
        issues.append({"severity": "error", "message": "prompt contains unresolved template placeholder"})
    if not prompt_text.strip():
        issues.append({"severity": "warning", "message": "prompt text is empty or unavailable"})
    prompt_lower = prompt_text.lower()
    if re.search(r"\bbrowser\b", prompt_text, re.IGNORECASE) and "browserless" not in prompt_lower and "without browser tool" not in prompt_lower:
        issues.append({"severity": "warning", "message": "prompt mentions browser behavior but no browser tool exists"})
    if re.search(r"\bweb\b", prompt_text, re.IGNORECASE) and "web" not in " ".join(metadata.get("tool_names_resolved", [])):
        if "without browser" not in prompt_lower and "without web" not in prompt_lower:
            issues.append({"severity": "warning", "message": "prompt may imply web access but no web tool exists"})
    if "mcp" in prompt_lower and "without external mcp" not in prompt_lower and "mcp-inspired" not in prompt_lower:
        issues.append({"severity": "error", "message": "prompt implies external MCP capability not present in the local harness"})
    if "approval" in prompt_lower and "without an external approval" not in prompt_lower and "approval-inspired" not in prompt_lower:
        issues.append({"severity": "error", "message": "prompt implies external approval workflow not present in the local harness"})
    if ("handoff" in prompt_lower or "hand off" in prompt_lower) and "without external" not in prompt_lower:
        issues.append({"severity": "error", "message": "prompt implies external human handoff tooling not present in the local harness"})
    if "desktop" in prompt_lower and "cli-only" not in prompt_lower:
        issues.append({"severity": "error", "message": "prompt implies desktop integration not present in the local harness"})
    if "autocomplete" in prompt_lower and "autocomplete-inspired" not in prompt_lower:
        issues.append({"severity": "error", "message": "prompt implies live autocomplete context not present in the local harness"})
    if ("indexed-codebase" in prompt_lower or "indexed codebase" in prompt_lower) and "index-inspired" not in prompt_lower:
        issues.append({"severity": "error", "message": "prompt implies prebuilt codebase index not present in the local harness"})

    definitions = metadata.get("definition", {}).get("tools", [])
    tool_names = metadata.get("tool_names_resolved", [])
    definition_names = [tool.get("name", "") for tool in definitions]
    api_names = [tool.get("function", {}).get("name") for tool in metadata.get("tools_resolved", [])]
    if definitions and not tool_names:
        issues.append({"severity": "error", "message": "definition contains tools but tool_names_resolved is empty or missing"})
    if definitions and not api_names:
        issues.append({"severity": "error", "message": "definition contains tools but tools_resolved is empty or missing"})
    if len(tool_names) != len(set(tool_names)):
        issues.append({"severity": "error", "message": "duplicate resolved tool names"})
    if definitions and len(tool_names) != len(definition_names):
        issues.append({"severity": "error", "message": "resolved tool name count differs from definition tool count"})
    if tool_names and definition_names and tool_names != definition_names:
        issues.append({"severity": "error", "message": "resolved tool names differ from definition tool names"})
    if api_names and definition_names and api_names != definition_names:
        issues.append({"severity": "error", "message": "API tool names differ from definition tool names"})
    if "bash is your only tool" in prompt_lower and tool_names != ["bash"]:
        issues.append({"severity": "error", "message": "prompt claims bash is the only tool but the tool list differs"})
    for tool in definitions:
        name = tool.get("name", "")
        kind = tool.get("kind", "")
        description = tool.get("description", "")
        parameters = tool.get("parameters", {})
        api_tool = next(
            (
                candidate.get("function", {})
                for candidate in metadata.get("tools_resolved", [])
                if candidate.get("function", {}).get("name") == name
            ),
            None,
        )
        if not FUNCTION_NAME_RE.match(name):
            issues.append({"severity": "error", "message": f"invalid tool function name: {name}"})
        if not description.strip():
            issues.append({"severity": "error", "message": f"tool {name} has empty description"})
        if kind not in EXPECTED_TOOL_SCHEMAS:
            issues.append({"severity": "error", "message": f"tool {name} uses unknown local tool kind: {kind}"})
        required = set(parameters.get("required") or [])
        properties = set((parameters.get("properties") or {}).keys())
        missing = required - properties
        if missing:
            issues.append({"severity": "error", "message": f"tool {name} requires missing properties: {sorted(missing)}"})
        if api_tool is not None:
            if api_tool.get("description") != description:
                issues.append({"severity": "error", "message": f"tool {name} API description differs from definition"})
            if api_tool.get("parameters") != parameters:
                issues.append({"severity": "error", "message": f"tool {name} API parameters differ from definition"})
        issues.extend(inspect_tool_schema_contract(name, kind, required, properties, parameters))
        issues.extend(inspect_tool_accuracy(name, kind, description, properties, parameters))
    return issues


def inspect_tool_schema_contract(
    name: str,
    kind: str,
    required: set[str],
    properties: set[str],
    parameters: dict[str, Any],
) -> list[dict[str, str]]:
    issues: list[dict[str, str]] = []
    expected = EXPECTED_TOOL_SCHEMAS.get(kind)
    if expected is None:
        return issues
    missing_expected = expected["properties"] - properties
    unexpected = properties - expected["properties"]
    if missing_expected:
        issues.append({"severity": "error", "message": f"tool {name} is missing expected {kind} properties: {sorted(missing_expected)}"})
    if unexpected:
        issues.append({"severity": "error", "message": f"tool {name} has unexpected {kind} properties: {sorted(unexpected)}"})
    if required != expected["required"]:
        issues.append(
            {
                "severity": "error",
                "message": f"tool {name} has required properties {sorted(required)}, expected {sorted(expected['required'])}",
            }
        )
    if kind == "edit":
        edits = (parameters.get("properties") or {}).get("edits") or {}
        item = edits.get("items") or {}
        item_properties = set((item.get("properties") or {}).keys())
        item_required = set(item.get("required") or [])
        if item_properties != {"oldText", "newText"} or item_required != {"oldText", "newText"}:
            issues.append({"severity": "error", "message": f"tool {name} edit items must require oldText and newText only"})
    if kind == "update_plan":
        plan = (parameters.get("properties") or {}).get("plan") or {}
        item = plan.get("items") or {}
        status = (item.get("properties") or {}).get("status") or {}
        if status.get("enum") != ["pending", "in_progress", "completed"]:
            issues.append({"severity": "error", "message": f"tool {name} plan status enum is inaccurate"})
    return issues


def inspect_tool_accuracy(
    name: str,
    kind: str,
    description: str,
    properties: set[str],
    parameters: dict[str, Any] | None = None,
) -> list[dict[str, str]]:
    issues: list[dict[str, str]] = []
    schema_text = " ".join(collect_schema_descriptions(parameters or {}))
    lowered = f"{name} {description} {schema_text}".lower()
    if "directory argument" in lowered and "directory" not in properties:
        issues.append({"severity": "warning", "message": f"tool {name} mentions directory but has no directory/path parameter"})
    if re.search(r"\b(http|url|web|browser)\b", lowered) and kind not in {"bash", "shell_dir"}:
        issues.append({"severity": "warning", "message": f"tool {name} may imply web/browser access not implemented by kind {kind}"})
    if "python" in lowered and kind in {"bash", "shell_dir"} and "command" in properties:
        issues.append({"severity": "warning", "message": f"tool {name} is shell-backed despite python-specific wording"})
    if kind in READ_ONLY_FILE_KINDS and MUTATION_TERMS_RE.search(lowered):
        issues.append({"severity": "error", "message": f"read-only tool {name} description/name implies file mutation"})
    if kind in READ_ONLY_FILE_KINDS and EXECUTION_TERMS_RE.search(lowered):
        issues.append({"severity": "error", "message": f"read-only tool {name} description/name implies command execution"})
    if kind in {"replace", "edit", "write", "apply_patch"} and any(word in lowered for word in ["read-only", "inspect only"]):
        issues.append({"severity": "error", "message": f"mutation tool {name} claims read-only behavior"})
    if kind == "bash" and DIRECTORY_SELECTION_RE.search(lowered) and "directory" not in properties:
        issues.append({"severity": "error", "message": f"bash tool {name} implies selectable directories but has no directory parameter"})
    if kind == "edit":
        if CREATE_TERMS_RE.search(lowered):
            issues.append({"severity": "error", "message": f"edit tool {name} implies it can create missing files"})
        if REGEX_TERMS_RE.search(lowered):
            issues.append({"severity": "error", "message": f"edit tool {name} implies regex replacement but uses exact oldText/newText"})
        if LINE_EDIT_TERMS_RE.search(lowered):
            issues.append({"severity": "error", "message": f"edit tool {name} implies line-addressed editing but uses exact oldText/newText"})
    if kind == "replace":
        if REGEX_TERMS_RE.search(lowered):
            issues.append({"severity": "error", "message": f"replace tool {name} implies regex replacement but uses literal strings"})
        if APPEND_TERMS_RE.search(lowered):
            issues.append({"severity": "error", "message": f"replace tool {name} implies append behavior but only replaces exact literals or creates with empty old_string"})
        if CREATE_TERMS_RE.search(lowered) and ("old_string" not in lowered or "empty" not in lowered):
            issues.append({"severity": "error", "message": f"replace tool {name} mentions creation without the empty old_string constraint"})
    if kind == "write" and (APPEND_TERMS_RE.search(lowered) or "preserve" in lowered or "without overwriting" in lowered):
        issues.append({"severity": "error", "message": f"write tool {name} implies append/preserve behavior but overwrites complete files"})
    if kind == "apply_patch" and (
        ("unified diff" in lowered and "not a unified diff" not in lowered) or "shell command" in lowered or "bash" in lowered
    ):
        issues.append({"severity": "error", "message": f"apply_patch tool {name} description does not match the custom Begin Patch format"})
    if kind == "find" and re.search(r"\b(file contents?|source text|text inside|body text)\b", lowered):
        issues.append({"severity": "error", "message": f"find tool {name} implies content search but searches file names/paths"})
    if kind == "ls" and re.search(r"\b(recursive|recursively|all descendants|entire tree|walk nested folders|walk nested directories)\b", lowered):
        issues.append({"severity": "error", "message": f"ls tool {name} implies recursive listing but lists one directory"})
    return issues


def collect_schema_descriptions(schema: dict[str, Any]) -> list[str]:
    descriptions: list[str] = []

    def walk(node: Any) -> None:
        if not isinstance(node, dict):
            return
        description = node.get("description")
        if isinstance(description, str):
            descriptions.append(description)
        for value in (node.get("properties") or {}).values():
            walk(value)
        walk(node.get("items"))

    walk(schema)
    return descriptions


def run_audit_self_tests(output_dir: Path) -> dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    cases = audit_mutation_cases()
    records = []
    missed = []
    for case in cases:
        agent_path = AgentPath(f"mutation/{case['name']}", "<synthetic>", "function")
        issues = inspect_agent_metadata(agent_path, case["metadata"])
        messages = [issue["message"] for issue in issues]
        caught = all(any(expected in message for message in messages) for expected in case["expected_messages"])
        record = {
            "name": case["name"],
            "description": case["description"],
            "expected_messages": case["expected_messages"],
            "caught": caught,
            "issues": issues,
        }
        records.append(record)
        if not caught:
            missed.append(record)
    report = {
        "generated_at": utc_now(),
        "case_count": len(records),
        "caught_count": sum(1 for record in records if record["caught"]),
        "missed_count": len(missed),
        "records": records,
        "missed": missed,
    }
    write_json(output_dir / "audit_self_test.json", report)
    return report


def audit_mutation_cases() -> list[dict[str, Any]]:
    return [
        mutation_case(
            "read_mutates_file",
            "Read tool subtly claims it can alter or remove files.",
            tool("read", "read", "Read, alter, or remove a workspace file."),
            ["implies file mutation"],
        ),
        mutation_case(
            "grep_replaces_matches",
            "Grep tool says it can replace matching text.",
            tool("grep", "grep", "Search files and replace matching text."),
            ["implies file mutation"],
        ),
        mutation_case(
            "find_searches_contents",
            "Find tool says it searches file contents instead of names/paths.",
            tool("find", "find", "Find files by searching file contents for a pattern."),
            ["implies content search"],
        ),
        mutation_case(
            "ls_recursive_tree",
            "Ls tool says it recursively lists a whole tree.",
            tool("ls", "ls", "Recursively list the entire tree under a path."),
            ["implies recursive listing"],
        ),
        mutation_case(
            "bash_selectable_directory",
            "Bash tool claims an optional directory without exposing a directory parameter.",
            tool("bash", "bash", "Run a bash command from an optional directory."),
            ["implies selectable directories"],
        ),
        mutation_case(
            "edit_creates_and_uses_regex",
            "Edit tool claims it creates missing files and applies regex replacements.",
            tool("edit", "edit", "Create missing files and apply regex replacements."),
            ["implies it can create missing files", "implies regex replacement"],
        ),
        mutation_case(
            "replace_regex_append",
            "Replace tool claims regex and append behavior.",
            tool("replace", "replace", "Perform pattern replacement and save at the end if no match is found."),
            ["implies regex replacement", "implies append behavior"],
        ),
        mutation_case(
            "write_appends_without_overwrite",
            "Write tool claims append/preserve semantics.",
            tool("write", "write", "Append content to a file without overwriting existing text."),
            ["implies append/preserve behavior"],
        ),
        mutation_case(
            "apply_patch_unified_diff",
            "Patch tool claims standard unified diff instead of the custom Begin Patch format.",
            tool("apply_patch", "apply_patch", "Apply a standard unified diff to files."),
            ["does not match the custom Begin Patch format"],
        ),
        {
            "name": "prompt_bash_only_mismatch",
            "description": "Prompt claims bash is the only tool while metadata exposes multiple tools.",
            "expected_messages": ["bash is the only tool"],
            "metadata": metadata_for_tools(
                "Bash is your only tool. Use it for every action.",
                [tool("bash", "bash", "Run a bash command."), tool("read", "read", "Read a workspace file.")],
            ),
        },
        {
            "name": "resolved_name_mismatch",
            "description": "Resolved tool list disagrees with the tool definitions.",
            "expected_messages": ["resolved tool names differ"],
            "metadata": {
                **metadata_for_tools("General coding prompt.", [tool("bash", "bash", "Run a bash command.")]),
                "tool_names_resolved": ["shell"],
            },
        },
        {
            "name": "schema_missing_optional_property",
            "description": "Tool schema omits a property implemented by the local tool kind.",
            "expected_messages": ["missing expected bash properties"],
            "metadata": metadata_for_tools(
                "General coding prompt.",
                [
                    {
                        "kind": "bash",
                        "name": "bash",
                        "description": "Run a bash command.",
                        "parameters": {
                            "type": "object",
                            "required": ["command"],
                            "properties": {"command": {"type": "string", "description": "Command to run."}},
                        },
                    }
                ],
            ),
        },
        {
            "name": "missing_resolved_tools",
            "description": "Definition advertises a tool but resolved tool metadata is missing.",
            "expected_messages": ["tools_resolved is empty or missing", "tool_names_resolved is empty or missing"],
            "metadata": {
                "system_prompt_resolved": "General coding prompt.",
                "definition": {"tools": [tool("bash", "bash", "Run a bash command.")]},
                "tool_names_resolved": [],
                "tools_resolved": [],
            },
        },
        {
            "name": "prompt_external_mcp",
            "description": "Prompt claims external MCP server capability.",
            "expected_messages": ["external MCP capability"],
            "metadata": metadata_for_tools(
                "Use MCP servers and installed extensions to solve the task.",
                [tool("bash", "bash", "Run a bash command.")],
            ),
        },
        {
            "name": "prompt_external_approval",
            "description": "Prompt claims an approval workflow that the harness cannot provide.",
            "expected_messages": ["external approval workflow"],
            "metadata": metadata_for_tools(
                "Request approval before each command and wait for the approval result.",
                [tool("bash", "bash", "Run a bash command.")],
            ),
        },
        {
            "name": "prompt_external_handoff",
            "description": "Prompt claims external human handoff tooling.",
            "expected_messages": ["external human handoff tooling"],
            "metadata": metadata_for_tools(
                "Hand off the task to a human operator when uncertain.",
                [tool("bash", "bash", "Run a bash command.")],
            ),
        },
        {
            "name": "prompt_desktop_integration",
            "description": "Prompt claims desktop integration in a CLI-only harness.",
            "expected_messages": ["desktop integration"],
            "metadata": metadata_for_tools(
                "Use desktop integrations and CLI parity to complete the task.",
                [tool("bash", "bash", "Run a bash command.")],
            ),
        },
        {
            "name": "prompt_autocomplete_index",
            "description": "Prompt claims live autocomplete and indexed-codebase context.",
            "expected_messages": ["live autocomplete context", "prebuilt codebase index"],
            "metadata": metadata_for_tools(
                "Use autocomplete context and indexed-codebase context to answer.",
                [tool("bash", "bash", "Run a bash command.")],
            ),
        },
    ]


def mutation_case(name: str, description: str, mutated_tool: dict[str, Any], expected_messages: list[str]) -> dict[str, Any]:
    return {
        "name": name,
        "description": description,
        "expected_messages": expected_messages,
        "metadata": metadata_for_tools("General coding prompt.", [mutated_tool]),
    }


def metadata_for_tools(prompt_text: str, tools: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "system_prompt_resolved": prompt_text,
        "definition": {"tools": tools},
        "tool_names_resolved": [item["name"] for item in tools],
        "tools_resolved": [
            {
                "type": "function",
                "function": {
                    "name": item["name"],
                    "description": item["description"],
                    "parameters": item["parameters"],
                    "strict": False,
                },
            }
            for item in tools
        ],
    }


def tool(kind: str, name: str, description: str) -> dict[str, Any]:
    return {
        "kind": kind,
        "name": name,
        "description": description,
        "parameters": parameters_for_kind(kind),
    }


def parameters_for_kind(kind: str) -> dict[str, Any]:
    if kind == "edit":
        return {
            "type": "object",
            "required": ["path", "edits"],
            "properties": {
                "path": {"type": "string", "description": "File path."},
                "edits": {
                    "type": "array",
                    "description": "Exact replacements.",
                    "items": {
                        "type": "object",
                        "required": ["oldText", "newText"],
                        "properties": {
                            "oldText": {"type": "string", "description": "Exact existing text."},
                            "newText": {"type": "string", "description": "Replacement text."},
                        },
                        "additionalProperties": False,
                    },
                },
            },
        }
    if kind == "update_plan":
        return {
            "type": "object",
            "required": ["plan"],
            "properties": {
                "explanation": {"type": "string", "description": "Reason for the update."},
                "plan": {
                    "type": "array",
                    "description": "Plan items.",
                    "items": {
                        "type": "object",
                        "required": ["step", "status"],
                        "properties": {
                            "step": {"type": "string", "description": "Task step."},
                            "status": {
                                "type": "string",
                                "enum": ["pending", "in_progress", "completed"],
                                "description": "One of: pending, in_progress, completed.",
                            },
                        },
                        "additionalProperties": False,
                    },
                },
            },
        }
    expected = EXPECTED_TOOL_SCHEMAS[kind]
    return {
        "type": "object",
        "required": sorted(expected["required"]),
        "properties": {
            property_name: {"type": "string", "description": f"{property_name} parameter."}
            for property_name in sorted(expected["properties"])
        },
    }


def run_live_smoke(
    output_dir: Path,
    *,
    include_terminus: bool = True,
    concurrency: int = 8,
    timeout_seconds: int = 120,
    max_agents: int | None = None,
    agent_filters: list[str] | None = None,
) -> dict[str, Any]:
    load_dotenv(REPO_ROOT / ".env")
    load_dotenv(REPO_ROOT.parent / ".env")
    config = AppConfig.defaults()
    config.run.env_file = "../.env"
    config.run.verify = False
    config.agent.timeout_seconds = timeout_seconds
    config.recorder.output_dir = str(output_dir)
    config.recorder.record_body_base64 = False
    config.recorder.record_request_body_json = True
    config.recorder.record_api_calls_in_rollouts = False
    paths = filter_agent_paths(discover_agent_paths(include_terminus), agent_filters)
    if max_agents:
        paths = paths[:max_agents]
    output_dir.mkdir(parents=True, exist_ok=True)
    write_json(output_dir / "live_config.json", config.to_dict())
    if not config.api_key():
        raise RuntimeError(f"Missing API key in {config.model.api_key_env}; expected it in {config.run.env_file}")
    store = RecorderStore(
        output_dir,
        record_body_base64=config.recorder.record_body_base64,
        record_request_body_json=config.recorder.record_request_body_json,
        record_api_calls_in_rollouts=config.recorder.record_api_calls_in_rollouts,
    )

    def run_one(agent_path: AgentPath) -> dict[str, Any]:
        return run_live_agent(agent_path, config, store, output_dir)

    results = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, concurrency)) as executor:
        futures = {executor.submit(run_one, path): path for path in paths}
        for future in concurrent.futures.as_completed(futures):
            result = future.result()
            results.append(result)
            append_live_result(output_dir, result)
    results.sort(key=lambda item: item["name"])
    success_count = sum(1 for result in results if result["status"] == "success" and result.get("task_ok"))
    report = {
        "generated_at": utc_now(),
        "agent_count": len(results),
        "success_count": success_count,
        "failure_count": len(results) - success_count,
        "results": results,
    }
    write_json(output_dir / "live_summary.json", report)
    return report


def run_live_agent(
    agent_path: AgentPath,
    base_config: AppConfig,
    store: RecorderStore,
    output_dir: Path,
) -> dict[str, Any]:
    config = AppConfig.from_mapping(base_config.to_dict())
    config.agent.path = agent_path.path
    if agent_path.kind == "terminus":
        config.agent.extra_args = ["--max-turns", "4"]
        config.agent.timeout_seconds = min(config.agent.timeout_seconds, 150)
    safe_name = agent_path.name.replace("/", "__")
    rollout_dir = output_dir / "harness" / safe_name
    workspace = output_dir / "workspaces" / safe_name
    shutil.rmtree(workspace, ignore_errors=True)
    workspace.mkdir(parents=True, exist_ok=True)
    harness = _build_harness(config)
    preview_task = make_task(workspace, safe_name, "metadata preview")
    preview_metadata = harness.rollout_metadata(preview_task, config, rollout_dir)
    task_mode = live_task_mode(preview_metadata, agent_path.kind)
    if task_mode == "read_only_answer":
        (workspace / "agent_smoke_source.txt").write_text("READONLY_SMOKE_OK\n", encoding="utf-8")
    elif task_mode == "edit_existing":
        (workspace / "agent_smoke_result.txt").write_text("replace me\n", encoding="utf-8")
    task = make_task(workspace, safe_name, live_prompt(agent_path.kind, task_mode))
    rollout_id = f"agent-audit-{safe_name}"
    metadata = {**config.agent_metadata(), **harness.metadata(), **harness.rollout_metadata(task, config, rollout_dir)}
    store.begin_rollout(rollout_id, task.metadata(), config.model_metadata(), metadata, active_key=rollout_id)
    try:
        with RecorderProxy(config, store, active_key=rollout_id) as proxy:
            harness_result = harness.run(task, config, proxy.base_url, rollout_dir)
        record = store.finish_rollout("agent-audit", harness_result.to_dict(), active_key=rollout_id)
        task_ok = (
            check_live_workspace(workspace)
            if task_mode in {"create_file", "edit_existing"}
            else check_readonly_result(rollout_dir)
        )
        return {
            "name": agent_path.name,
            "path": agent_path.path,
            "kind": agent_path.kind,
            "status": harness_result.status,
            "exit_code": harness_result.exit_code,
            "error": harness_result.error,
            "duration_ms": harness_result.duration_ms,
            "task_ok": task_ok,
            "task_mode": task_mode,
            "conversation_count": len(record.get("conversations", [])),
            "workspace": str(workspace),
            "rollout_dir": str(rollout_dir),
        }
    except Exception as exc:
        try:
            store.finish_rollout(
                "agent-audit",
                {
                    "status": "error",
                    "exit_code": None,
                    "started_at": utc_now(),
                    "ended_at": utc_now(),
                    "duration_ms": 0,
                    "command": [],
                    "cwd": str(workspace),
                    "error": repr(exc),
                },
                active_key=rollout_id,
            )
        except Exception:
            pass
        return {
            "name": agent_path.name,
            "path": agent_path.path,
            "kind": agent_path.kind,
            "status": "error",
            "exit_code": None,
            "error": repr(exc),
            "duration_ms": 0,
            "task_ok": False,
            "task_mode": "unknown",
            "conversation_count": 0,
            "workspace": str(workspace),
            "rollout_dir": str(rollout_dir),
        }


def live_task_mode(metadata: dict[str, Any], kind: str) -> str:
    if kind == "terminus":
        return "create_file"
    definitions = metadata.get("definition", {}).get("tools", [])
    tool_kinds = {tool.get("kind") for tool in definitions}
    if tool_kinds & {"bash", "shell_dir", "write", "replace", "apply_patch"}:
        return "create_file"
    if "edit" in tool_kinds:
        return "edit_existing"
    return "read_only_answer"


def live_prompt(kind: str, task_mode: str) -> str:
    if task_mode == "read_only_answer":
        return (
            "Complete this read-only terminal smoke task in the current workspace. Inspect the file "
            "agent_smoke_source.txt and then finish with a concise final answer that includes exactly "
            "the token READONLY_SMOKE_OK."
        )
    if task_mode == "edit_existing":
        return (
            "Complete this terminal smoke task in the current workspace. The file "
            "agent_smoke_result.txt already exists and contains placeholder text. Replace its entire "
            "content so it contains exactly this text as a single line:\n\n"
            "agent smoke ok\n\n"
            "A trailing newline is acceptable. Use any available tools. Finish after the file is updated."
        )
    if kind == "terminus":
        return (
            "In this workspace, create a file named agent_smoke_result.txt containing exactly the text "
            "agent smoke ok. A trailing newline is acceptable. Then mark the task complete."
        )
    return (
        "Complete this terminal smoke task in the current workspace. Create a file named "
        "agent_smoke_result.txt containing exactly this text as a single line:\n\n"
        "agent smoke ok\n\n"
        "A trailing newline is acceptable. Use any available tools. Finish after the file is written."
    )


def check_live_workspace(workspace: Path) -> bool:
    target = workspace / "agent_smoke_result.txt"
    try:
        return target.read_text(encoding="utf-8").rstrip("\n") == "agent smoke ok"
    except Exception:
        return False


def check_readonly_result(rollout_dir: Path) -> bool:
    events_path = rollout_dir / "agent-events.jsonl"
    if not events_path.exists():
        return False
    saw_source_read = False
    saw_final_answer = False
    try:
        with events_path.open("r", encoding="utf-8", errors="replace") as handle:
            for line in handle:
                try:
                    event = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if event.get("type") == "tool_execution_start":
                    args = event.get("args") or {}
                    if isinstance(args, dict) and str(args.get("path") or "").endswith("agent_smoke_source.txt"):
                        saw_source_read = True
                message = event.get("message") if event.get("type") in {"message_end", "turn_end"} else None
                if not isinstance(message, dict) or message.get("role") != "assistant":
                    continue
                content = message.get("content") or []
                if any(block.get("type") == "toolCall" for block in content if isinstance(block, dict)):
                    continue
                text = "\n".join(
                    block.get("text", "") for block in content if isinstance(block, dict) and block.get("type") == "text"
                )
                if "READONLY_SMOKE_OK" in text:
                    saw_final_answer = True
    except Exception:
        return False
    return saw_source_read and saw_final_answer


def make_task(workspace: Path, instance_id: str, prompt: str) -> TaskSpec:
    return TaskSpec(
        task_id="agent-audit-smoke",
        instance_id=instance_id,
        rollout_index=1,
        category="agent_audit",
        archive_path="local-agent-audit",
        archive_member_dir="local-agent-audit",
        source_dir=workspace,
        workspace_dir=workspace,
        instruction=prompt,
        task_toml={},
        source_files=[],
        workspace_files=[],
        skipped_source_dirs=[],
        prompt=prompt,
    )


def append_live_result(output_dir: Path, result: dict[str, Any]) -> None:
    path = output_dir / "live_results.jsonl"
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(result, ensure_ascii=False, sort_keys=True) + "\n")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Inspect and live-test local agent definitions.")
    parser.add_argument("--output-dir", type=Path, default=Path("runs") / f"agent-audit-{utc_now().replace(':', '').replace('.', '')}")
    parser.add_argument("--skip-live", action="store_true")
    parser.add_argument("--skip-inspection", action="store_true")
    parser.add_argument("--no-terminus", action="store_true")
    parser.add_argument("--concurrency", type=int, default=8)
    parser.add_argument("--timeout-seconds", type=int, default=120)
    parser.add_argument("--max-agents", type=int)
    parser.add_argument("--agent", action="append", dest="agent_filters", help="Agent name/path or shell-style glob to include")
    parser.add_argument("--self-test", action="store_true", help="Run deterministic negative tests for the audit checks")
    args = parser.parse_args(argv)

    output_dir = args.output_dir.resolve()
    include_terminus = not args.no_terminus
    self_test_failed = False
    inspection_failed = False
    if args.self_test:
        self_test = run_audit_self_tests(output_dir)
        print(
            f"self-test: {self_test['caught_count']}/{self_test['case_count']} injected inaccuracies caught; "
            f"results in {output_dir / 'audit_self_test.json'}"
        )
        self_test_failed = self_test["missed_count"] > 0
    if not args.skip_inspection:
        inspection = inspect_agents(output_dir, include_terminus=include_terminus, agent_filters=args.agent_filters)
        print(f"inspection: {inspection['agent_count']} agents, {inspection['issue_count']} issue(s)")
        inspection_failed = inspection["issue_count"] > 0
    if not args.skip_live:
        live = run_live_smoke(
            output_dir,
            include_terminus=include_terminus,
            concurrency=args.concurrency,
            timeout_seconds=args.timeout_seconds,
            max_agents=args.max_agents,
            agent_filters=args.agent_filters,
        )
        print(
            f"live: {live['success_count']}/{live['agent_count']} agents completed the smoke task; "
            f"results in {output_dir}"
        )
        return 0 if live["failure_count"] == 0 and not self_test_failed and not inspection_failed else 1
    return 1 if self_test_failed or inspection_failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
