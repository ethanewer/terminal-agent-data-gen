from __future__ import annotations

import copy
import json
import mimetypes
import os
import re
import signal
import subprocess
import tempfile
import time
import unicodedata
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, ClassVar


DEFAULT_MAX_LINES = 2000
DEFAULT_MAX_BYTES = 50 * 1024
GREP_MAX_LINE_LENGTH = 500
GREP_DEFAULT_LIMIT = 100
FIND_DEFAULT_LIMIT = 1000
LS_DEFAULT_LIMIT = 500


@dataclass
class ToolDefinition:
    name: str
    label: str
    description: str
    parameters: dict[str, Any]
    execute: Callable[[dict[str, Any]], dict[str, Any]]
    prompt_snippet: str | None = None
    prompt_guidelines: list[str] = field(default_factory=list)
    prepare_arguments: Callable[[dict[str, Any]], dict[str, Any]] | None = None

    def api_definition(self) -> dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
                "strict": False,
            },
        }


@dataclass
class Tool:
    """Configurable model-facing wrapper around a built-in terminal tool."""

    tool_name: str | None = None
    tool_description: str | None = None
    extra_parameter_descriptions: dict[str, str] = field(default_factory=dict, repr=False)

    default_name: ClassVar[str] = ""
    parameter_description_fields: ClassVar[dict[str, str]] = {}

    @property
    def resolved_name(self) -> str:
        return self.tool_name or self.default_name

    def build(self, cwd: Path) -> ToolDefinition:
        raise NotImplementedError

    def parameter_descriptions(self) -> dict[str, str]:
        descriptions = dict(self.extra_parameter_descriptions)
        for parameter_path, field_name in self.parameter_description_fields.items():
            value = getattr(self, field_name, None)
            if value is not None:
                descriptions[parameter_path] = value
        return descriptions

    def customize(self, tool: ToolDefinition) -> ToolDefinition:
        return customize_tool_definition(
            tool,
            name=self.resolved_name,
            description=self.tool_description,
            parameter_descriptions=self.parameter_descriptions(),
        )


def customize_tool_definition(
    tool: ToolDefinition,
    *,
    name: str | None = None,
    description: str | None = None,
    parameter_descriptions: dict[str, str] | None = None,
) -> ToolDefinition:
    parameters = copy.deepcopy(tool.parameters)
    for parameter_path, parameter_description in (parameter_descriptions or {}).items():
        set_parameter_description(parameters, parameter_path, parameter_description)
    return ToolDefinition(
        name=name or tool.name,
        label=tool.label,
        description=description or tool.description,
        parameters=parameters,
        execute=tool.execute,
        prompt_snippet=tool.prompt_snippet,
        prompt_guidelines=list(tool.prompt_guidelines),
        prepare_arguments=tool.prepare_arguments,
    )


def set_parameter_description(schema: dict[str, Any], parameter_path: str, description: str) -> None:
    parts = [part.removesuffix("[]") for part in parameter_path.split(".") if part]
    node: dict[str, Any] = schema
    for part in parts:
        if node.get("type") == "array" and isinstance(node.get("items"), dict):
            node = node["items"]
        properties = node.get("properties") if isinstance(node, dict) else None
        if not isinstance(properties, dict) or part not in properties:
            return
        node = properties[part]
    if isinstance(node, dict):
        node["description"] = description


def validate_tool_arguments(tool: ToolDefinition, args: dict[str, Any]) -> dict[str, Any]:
    if not isinstance(args, dict):
        raise ValueError(format_validation_error(tool.name, "root", "Expected object", args))
    schema = tool.parameters
    coerced = coerce_object(args, schema)
    required = schema.get("required") or []
    errors = []
    for key in required:
        if key not in coerced:
            errors.append(f"  - {key}: Expected required property")
    properties = schema.get("properties") or {}
    for key, value in coerced.items():
        prop_schema = properties.get(key)
        if prop_schema is None:
            if schema.get("additionalProperties") is False:
                errors.append(f"  - {key}: Unexpected property")
            continue
        errors.extend(validate_schema_value(value, prop_schema, key))
    if errors:
        error_text = "\n".join(errors)
        raise ValueError(
            f"Validation failed for tool \"{tool.name}\":\n{error_text}\n\n"
            f"Received arguments:\n{json.dumps(args, indent=2, ensure_ascii=False)}"
        )
    return coerced


def coerce_object(args: dict[str, Any], schema: dict[str, Any]) -> dict[str, Any]:
    properties = schema.get("properties") or {}
    result = dict(args)
    for key, prop_schema in properties.items():
        if key in result:
            result[key] = coerce_value(result[key], prop_schema)
    return result


def coerce_value(value: Any, schema: dict[str, Any]) -> Any:
    expected = schema.get("type")
    if expected == "number" and isinstance(value, str):
        try:
            return float(value)
        except ValueError:
            return value
    if expected == "boolean" and isinstance(value, str):
        if value.lower() == "true":
            return True
        if value.lower() == "false":
            return False
    if expected == "string" and not isinstance(value, (dict, list)) and value is not None:
        return str(value)
    if expected == "array" and isinstance(value, list):
        return [coerce_value(item, schema.get("items") or {}) for item in value]
    if expected == "object" and isinstance(value, dict):
        return coerce_object(value, schema)
    return value


def validate_schema_value(value: Any, schema: dict[str, Any], path: str) -> list[str]:
    expected = schema.get("type")
    errors = []
    if expected == "string" and not isinstance(value, str):
        errors.append(f"  - {path}: Expected string")
    elif expected == "number" and not isinstance(value, (int, float)):
        errors.append(f"  - {path}: Expected number")
    elif expected == "boolean" and not isinstance(value, bool):
        errors.append(f"  - {path}: Expected boolean")
    elif expected == "array":
        if not isinstance(value, list):
            errors.append(f"  - {path}: Expected array")
        else:
            item_schema = schema.get("items") or {}
            for index, item in enumerate(value):
                errors.extend(validate_schema_value(item, item_schema, f"{path}.{index}"))
    elif expected == "object":
        if not isinstance(value, dict):
            errors.append(f"  - {path}: Expected object")
        else:
            for key in schema.get("required") or []:
                if key not in value:
                    errors.append(f"  - {path}.{key}: Expected required property")
            for key, item in value.items():
                prop_schema = (schema.get("properties") or {}).get(key)
                if prop_schema is None:
                    if schema.get("additionalProperties") is False:
                        errors.append(f"  - {path}.{key}: Unexpected property")
                    continue
                errors.extend(validate_schema_value(item, prop_schema, f"{path}.{key}"))
    return errors


def format_validation_error(tool_name: str, path: str, message: str, args: Any) -> str:
    return f"Validation failed for tool \"{tool_name}\":\n  - {path}: {message}\n\nReceived arguments:\n{json.dumps(args, indent=2, ensure_ascii=False)}"


def create_error_tool_result(message: str) -> dict[str, Any]:
    return {"content": [{"type": "text", "text": message}], "details": {}}


def default_agent_max_tokens(model_max_tokens: int) -> int | None:
    if model_max_tokens > 0:
        return min(model_max_tokens, 32000)
    return None


def map_deepseek_reasoning_effort(effort: str) -> str:
    if effort in {"xhigh", "max"}:
        return "max"
    return "high"


def detect_line_ending(content: str) -> str:
    crlf = content.find("\r\n")
    lf = content.find("\n")
    if lf == -1 or crlf == -1:
        return "\n"
    return "\r\n" if crlf < lf else "\n"


def normalize_to_lf(text: str) -> str:
    return text.replace("\r\n", "\n").replace("\r", "\n")


def restore_line_endings(text: str, ending: str) -> str:
    return text.replace("\n", "\r\n") if ending == "\r\n" else text


def strip_bom(content: str) -> tuple[str, str]:
    if content.startswith("\ufeff"):
        return "\ufeff", content[1:]
    return "", content


def normalize_for_fuzzy_match(text: str) -> str:
    normalized = unicodedata.normalize("NFKC", text)
    normalized = "\n".join(line.rstrip() for line in normalized.split("\n"))
    normalized = normalized.replace("\u2018", "'").replace("\u2019", "'").replace("\u201a", "'").replace("\u201b", "'")
    normalized = normalized.replace("\u201c", '"').replace("\u201d", '"').replace("\u201e", '"').replace("\u201f", '"')
    normalized = normalized.translate(
        str.maketrans({"\u2010": "-", "\u2011": "-", "\u2012": "-", "\u2013": "-", "\u2014": "-", "\u2015": "-", "\u2212": "-"})
    )
    normalized = normalized.translate(
        str.maketrans(
            {
                "\u00a0": " ",
                "\u2002": " ",
                "\u2003": " ",
                "\u2004": " ",
                "\u2005": " ",
                "\u2006": " ",
                "\u2007": " ",
                "\u2008": " ",
                "\u2009": " ",
                "\u200a": " ",
                "\u202f": " ",
                "\u205f": " ",
                "\u3000": " ",
            }
        )
    )
    return normalized


def fuzzy_find_text(content: str, old_text: str) -> tuple[bool, int, int, bool, str]:
    exact = content.find(old_text)
    if exact != -1:
        return True, exact, len(old_text), False, content
    fuzzy_content = normalize_for_fuzzy_match(content)
    fuzzy_old = normalize_for_fuzzy_match(old_text)
    fuzzy_index = fuzzy_content.find(fuzzy_old)
    if fuzzy_index == -1:
        return False, -1, 0, False, content
    return True, fuzzy_index, len(fuzzy_old), True, fuzzy_content


def count_occurrences(content: str, old_text: str) -> int:
    fuzzy_content = normalize_for_fuzzy_match(content)
    fuzzy_old = normalize_for_fuzzy_match(old_text)
    return fuzzy_content.count(fuzzy_old)


def apply_edits_to_normalized_content(normalized_content: str, edits: list[dict[str, str]], path: str) -> tuple[str, str]:
    normalized_edits = [{"oldText": normalize_to_lf(edit["oldText"]), "newText": normalize_to_lf(edit["newText"])} for edit in edits]
    for index, edit in enumerate(normalized_edits):
        if len(edit["oldText"]) == 0:
            if len(normalized_edits) == 1:
                raise ValueError(f"oldText must not be empty in {path}.")
            raise ValueError(f"edits[{index}].oldText must not be empty in {path}.")
    initial = [fuzzy_find_text(normalized_content, edit["oldText"]) for edit in normalized_edits]
    base_content = normalize_for_fuzzy_match(normalized_content) if any(match[3] for match in initial) else normalized_content
    matched = []
    total = len(normalized_edits)
    for index, edit in enumerate(normalized_edits):
        found, match_index, match_length, _used, _content = fuzzy_find_text(base_content, edit["oldText"])
        if not found:
            if total == 1:
                raise ValueError(f"Could not find the exact text in {path}. The old text must match exactly including all whitespace and newlines.")
            raise ValueError(f"Could not find edits[{index}] in {path}. The oldText must match exactly including all whitespace and newlines.")
        occurrences = count_occurrences(base_content, edit["oldText"])
        if occurrences > 1:
            if total == 1:
                raise ValueError(f"Found {occurrences} occurrences of the text in {path}. The text must be unique. Please provide more context to make it unique.")
            raise ValueError(f"Found {occurrences} occurrences of edits[{index}] in {path}. Each oldText must be unique. Please provide more context to make it unique.")
        matched.append({"editIndex": index, "matchIndex": match_index, "matchLength": match_length, "newText": edit["newText"]})
    matched.sort(key=lambda item: item["matchIndex"])
    for index in range(1, len(matched)):
        previous = matched[index - 1]
        current = matched[index]
        if previous["matchIndex"] + previous["matchLength"] > current["matchIndex"]:
            raise ValueError(f"edits[{previous['editIndex']}] and edits[{current['editIndex']}] overlap in {path}. Merge them into one edit or target disjoint regions.")
    new_content = base_content
    for edit in reversed(matched):
        new_content = new_content[: edit["matchIndex"]] + edit["newText"] + new_content[edit["matchIndex"] + edit["matchLength"] :]
    if base_content == new_content:
        if total == 1:
            raise ValueError(f"No changes made to {path}. The replacement produced identical content. This might indicate an issue with special characters or the text not existing as expected.")
        raise ValueError(f"No changes made to {path}. The replacements produced identical content.")
    return base_content, new_content


def generate_diff_string(old_content: str, new_content: str, context_lines: int = 4) -> dict[str, Any]:
    import difflib

    old_lines = old_content.split("\n")
    new_lines = new_content.split("\n")
    diff = list(difflib.ndiff(old_lines, new_lines))
    output = []
    old_num = 1
    new_num = 1
    width = len(str(max(len(old_lines), len(new_lines))))
    first_changed = None
    for line in diff:
        tag = line[:2]
        text = line[2:]
        if tag == "  ":
            old_num += 1
            new_num += 1
            continue
        if tag == "- ":
            output.append(f"-{str(old_num).rjust(width)} {text}")
            old_num += 1
            if first_changed is None:
                first_changed = new_num
        elif tag == "+ ":
            output.append(f"+{str(new_num).rjust(width)} {text}")
            new_num += 1
            if first_changed is None:
                first_changed = new_num
    return {"diff": "\n".join(output), "firstChangedLine": first_changed}


def repair_json(value: str) -> str:
    repaired = []
    in_string = False
    index = 0
    valid_escapes = {'"', "\\", "/", "b", "f", "n", "r", "t", "u"}
    while index < len(value):
        char = value[index]
        if not in_string:
            repaired.append(char)
            if char == '"':
                in_string = True
            index += 1
            continue
        if char == '"':
            repaired.append(char)
            in_string = False
            index += 1
            continue
        if char == "\\":
            next_char = value[index + 1] if index + 1 < len(value) else None
            if next_char == "u" and re.match(r"^[0-9a-fA-F]{4}$", value[index + 2 : index + 6]):
                repaired.append(value[index : index + 6])
                index += 6
                continue
            if next_char in valid_escapes:
                repaired.append("\\" + next_char)
                index += 2
                continue
            repaired.append("\\\\")
            index += 1
            continue
        code = ord(char)
        if 0 <= code <= 0x1F:
            repaired.append({"\b": "\\b", "\f": "\\f", "\n": "\\n", "\r": "\\r", "\t": "\\t"}.get(char, f"\\u{code:04x}"))
        else:
            repaired.append(char)
        index += 1
    return "".join(repaired)


def truncate_head(content: str, options: dict[str, int] | None = None) -> dict[str, Any]:
    max_lines = (options or {}).get("maxLines", DEFAULT_MAX_LINES)
    max_bytes = (options or {}).get("maxBytes", DEFAULT_MAX_BYTES)
    total_bytes = byte_len(content)
    lines = content.split("\n")
    total_lines = len(lines)
    if total_lines <= max_lines and total_bytes <= max_bytes:
        return truncation_result(content, False, None, total_lines, total_bytes, total_lines, total_bytes, False, False, max_lines, max_bytes)
    if byte_len(lines[0]) > max_bytes:
        return truncation_result("", True, "bytes", total_lines, total_bytes, 0, 0, False, True, max_lines, max_bytes)
    output_lines = []
    output_bytes = 0
    truncated_by = "lines"
    for index, line in enumerate(lines[:max_lines]):
        line_bytes = byte_len(line) + (1 if index > 0 else 0)
        if output_bytes + line_bytes > max_bytes:
            truncated_by = "bytes"
            break
        output_lines.append(line)
        output_bytes += line_bytes
    if len(output_lines) >= max_lines and output_bytes <= max_bytes:
        truncated_by = "lines"
    output = "\n".join(output_lines)
    return truncation_result(output, True, truncated_by, total_lines, total_bytes, len(output_lines), byte_len(output), False, False, max_lines, max_bytes)


def truncate_tail(content: str, options: dict[str, int] | None = None) -> dict[str, Any]:
    max_lines = (options or {}).get("maxLines", DEFAULT_MAX_LINES)
    max_bytes = (options or {}).get("maxBytes", DEFAULT_MAX_BYTES)
    total_bytes = byte_len(content)
    lines = content.split("\n")
    total_lines = len(lines)
    if total_lines <= max_lines and total_bytes <= max_bytes:
        return truncation_result(content, False, None, total_lines, total_bytes, total_lines, total_bytes, False, False, max_lines, max_bytes)
    output_lines = []
    output_bytes = 0
    truncated_by = "lines"
    last_line_partial = False
    for line in reversed(lines):
        if len(output_lines) >= max_lines:
            break
        line_bytes = byte_len(line) + (1 if output_lines else 0)
        if output_bytes + line_bytes > max_bytes:
            truncated_by = "bytes"
            if not output_lines:
                truncated_line = truncate_string_to_bytes_from_end(line, max_bytes)
                output_lines.insert(0, truncated_line)
                output_bytes = byte_len(truncated_line)
                last_line_partial = True
            break
        output_lines.insert(0, line)
        output_bytes += line_bytes
    if len(output_lines) >= max_lines and output_bytes <= max_bytes:
        truncated_by = "lines"
    output = "\n".join(output_lines)
    return truncation_result(output, True, truncated_by, total_lines, total_bytes, len(output_lines), byte_len(output), last_line_partial, False, max_lines, max_bytes)


def truncation_result(
    content: str,
    truncated: bool,
    truncated_by: str | None,
    total_lines: int,
    total_bytes: int,
    output_lines: int,
    output_bytes: int,
    last_line_partial: bool,
    first_line_exceeds_limit: bool,
    max_lines: int,
    max_bytes: int,
) -> dict[str, Any]:
    return {
        "content": content,
        "truncated": truncated,
        "truncatedBy": truncated_by,
        "totalLines": total_lines,
        "totalBytes": total_bytes,
        "outputLines": output_lines,
        "outputBytes": output_bytes,
        "lastLinePartial": last_line_partial,
        "firstLineExceedsLimit": first_line_exceeds_limit,
        "maxLines": max_lines,
        "maxBytes": max_bytes,
    }


def truncate_string_to_bytes_from_end(value: str, max_bytes: int) -> str:
    data = value.encode("utf-8")
    if len(data) <= max_bytes:
        return value
    start = len(data) - max_bytes
    while start < len(data) and (data[start] & 0xC0) == 0x80:
        start += 1
    return data[start:].decode("utf-8", errors="ignore")


def truncate_line(line: str, max_chars: int = GREP_MAX_LINE_LENGTH) -> tuple[str, bool]:
    if len(line) <= max_chars:
        return line, False
    return f"{line[:max_chars]}... [truncated]", True


def format_size(bytes_count: int) -> str:
    if bytes_count < 1024:
        return f"{bytes_count}B"
    if bytes_count < 1024 * 1024:
        return f"{bytes_count / 1024:.1f}KB"
    return f"{bytes_count / (1024 * 1024):.1f}MB"


def byte_len(value: str) -> int:
    return len(value.encode("utf-8"))


def temp_agent_output_path() -> str:
    return str(Path(tempfile.gettempdir()) / f"agent-bash-{os.urandom(8).hex()}.log")


UNICODE_SPACES = re.compile(r"[\u00A0\u2000-\u200A\u202F\u205F\u3000]")


def expand_path(file_path: str) -> str:
    normalized = UNICODE_SPACES.sub(" ", file_path[1:] if file_path.startswith("@") else file_path)
    if normalized == "~":
        return str(Path.home())
    if normalized.startswith("~/"):
        return str(Path.home()) + normalized[1:]
    return normalized


def resolve_to_cwd(file_path: str, cwd: Path) -> Path:
    expanded = expand_path(file_path)
    path = Path(expanded)
    return path if path.is_absolute() else (cwd / path).resolve()


def resolve_read_path(file_path: str, cwd: Path) -> Path:
    resolved = resolve_to_cwd(file_path, cwd)
    if resolved.exists():
        return resolved
    nfd_variant = unicodedata.normalize("NFD", str(resolved))
    variants = [
        str(resolved).replace(" AM.", "\u202fAM.").replace(" PM.", "\u202fPM."),
        nfd_variant,
        str(resolved).replace("'", "\u2019"),
        nfd_variant.replace("'", "\u2019"),
    ]
    for variant in variants:
        candidate = Path(variant)
        if variant != str(resolved) and candidate.exists():
            return candidate
    return resolved


def detect_supported_image_mime_type(path: Path) -> str | None:
    data = path.read_bytes()[:16]
    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image/png"
    if data.startswith(b"\xff\xd8\xff"):
        return "image/jpeg"
    if data.startswith(b"GIF87a") or data.startswith(b"GIF89a"):
        return "image/gif"
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "image/webp"
    guessed, _ = mimetypes.guess_type(path)
    return guessed if guessed in {"image/png", "image/jpeg", "image/gif", "image/webp"} else None


def sanitize_surrogates(text: str) -> str:
    return text.encode("utf-16", "surrogatepass").decode("utf-16", "replace")


def escape_xml(value: str) -> str:
    return (
        value.replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace('"', "&quot;")
        .replace("'", "&apos;")
    )


def parse_timestamp_ms(value: str | None) -> int:
    if not value:
        return now_ms()
    try:
        return int(datetime.fromisoformat(value.replace("Z", "+00:00")).timestamp() * 1000)
    except Exception:
        return now_ms()


def now_ms() -> int:
    return int(time.time() * 1000)


def terminate_process_group(process: subprocess.Popen[Any], sig: signal.Signals) -> None:
    try:
        os.killpg(process.pid, sig)
    except ProcessLookupError:
        return
    except Exception:
        process.kill()
