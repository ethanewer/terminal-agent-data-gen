from __future__ import annotations

from datetime import datetime
from pathlib import Path


def build_system_prompt(
    *,
    cwd: Path,
    selected_tools: list[str],
    tool_snippets: dict[str, str],
    prompt_guidelines: list[str],
    custom_prompt: str | None,
    append_system_prompt: str | None,
    context_files: list[dict[str, str]],
    tool_labels: list[str] | None = None,
) -> str:
    prompt_cwd = str(cwd).replace("\\", "/")
    date = datetime.now().strftime("%Y-%m-%d")
    tool_capabilities = tool_labels or selected_tools
    append_section = f"\n\n{append_system_prompt}" if append_system_prompt else ""
    if custom_prompt:
        prompt = custom_prompt
        if append_section:
            prompt += append_section
        prompt = append_project_context(prompt, context_files)
        prompt += f"\nCurrent date: {date}"
        prompt += f"\nCurrent working directory: {prompt_cwd}"
        return prompt

    visible_tools = [name for name in selected_tools if tool_snippets.get(name)]
    tools_list = "\n".join(f"- {name}: {tool_snippets[name]}" for name in visible_tools) if visible_tools else "(none)"
    guidelines_list: list[str] = []
    guidelines_set: set[str] = set()

    def add_guideline(guideline: str) -> None:
        if guideline in guidelines_set:
            return
        guidelines_set.add(guideline)
        guidelines_list.append(guideline)

    has_bash = "bash" in tool_capabilities
    has_grep = "grep" in tool_capabilities
    has_find = "find" in tool_capabilities
    has_ls = "ls" in tool_capabilities
    has_read = "read" in tool_capabilities
    if has_bash and not has_grep and not has_find and not has_ls:
        add_guideline("Use bash for file operations like ls, rg, find")
    elif has_bash and (has_grep or has_find or has_ls):
        add_guideline("Prefer grep/find/ls tools over bash for file exploration (faster, respects .gitignore)")
    for guideline in prompt_guidelines:
        normalized = guideline.strip()
        if normalized:
            add_guideline(normalized)
    add_guideline("Be concise in your responses")
    add_guideline("Show file paths clearly when working with files")
    guidelines = "\n".join(f"- {guideline}" for guideline in guidelines_list)
    readme_path, docs_path, examples_path = agent_documentation_paths()
    prompt = f"""You are an expert coding assistant operating inside pi, a coding agent harness. You help users by reading files, executing commands, editing code, and writing new files.

Available tools:
{tools_list}

In addition to the tools above, you may have access to other custom tools depending on the project.

Guidelines:
{guidelines}

Pi documentation (read only when the user asks about pi itself, its SDK, extensions, themes, or TUI):
- Main documentation: {readme_path}
- Additional docs: {docs_path}
- Examples: {examples_path} (extensions, custom tools, SDK)
- When asked about: extensions (docs/extensions.md, examples/extensions/), themes (docs/themes.md), prompt templates (docs/prompt-templates.md), TUI components (docs/tui.md), keybindings (docs/keybindings.md), SDK integrations (docs/sdk.md), custom providers (docs/custom-provider.md), adding models (docs/models.md), pi packages (docs/packages.md)
- When working on pi topics, read the docs and examples, and follow .md cross-references before implementing
- Always read pi .md files completely and follow links to related docs (e.g., tui.md for TUI API details)"""
    if append_section:
        prompt += append_section
    prompt = append_project_context(prompt, context_files)
    prompt += f"\nCurrent date: {date}"
    prompt += f"\nCurrent working directory: {prompt_cwd}"
    return prompt


def append_project_context(prompt: str, context_files: list[dict[str, str]]) -> str:
    if not context_files:
        return prompt
    prompt += "\n\n# Project Context\n\n"
    prompt += "Project-specific instructions and guidelines:\n\n"
    for context_file in context_files:
        prompt += f"## {context_file['path']}\n\n{context_file['content']}\n\n"
    return prompt


def agent_documentation_paths() -> tuple[str, str, str]:
    base = Path(__file__).resolve().parents[2] / "pi-coding-agent-compat"
    return (str((base / "README.md").resolve()), str((base / "docs").resolve()), str((base / "examples").resolve()))


def resolve_prompt_input(input_value: str | None, cwd: Path) -> str | None:
    if not input_value:
        return None
    path = Path(input_value)
    if not path.is_absolute():
        path = cwd / path
    if path.exists():
        try:
            return path.read_text(encoding="utf-8")
        except Exception:
            return input_value
    return input_value


def load_project_context_files(cwd: Path, agent_dir: Path) -> list[dict[str, str]]:
    context_files: list[dict[str, str]] = []
    seen: set[Path] = set()
    global_context = load_context_file_from_dir(agent_dir)
    if global_context:
        context_files.append(global_context)
        seen.add(Path(global_context["path"]))
    ancestor_context_files = []
    current = cwd.resolve()
    root = Path("/")
    while True:
        context_file = load_context_file_from_dir(current)
        if context_file and Path(context_file["path"]) not in seen:
            ancestor_context_files.insert(0, context_file)
            seen.add(Path(context_file["path"]))
        if current == root:
            break
        parent = current.parent
        if parent == current:
            break
        current = parent
    context_files.extend(ancestor_context_files)
    return context_files


def load_context_file_from_dir(directory: Path) -> dict[str, str] | None:
    for filename in ("AGENTS.md", "CLAUDE.md"):
        path = directory / filename
        if path.exists():
            try:
                return {"path": str(path), "content": path.read_text(encoding="utf-8")}
            except Exception:
                return None
    return None


def build_agent_system_prompt(
    *,
    cwd: Path,
    selected_tools: list[str],
    tool_snippets: dict[str, str],
    prompt_guidelines: list[str],
    custom_prompt: str | None,
    append_system_prompt: str | None,
    context_files: list[dict[str, str]],
    tool_labels: list[str] | None = None,
) -> str:
    return build_system_prompt(
        cwd=cwd,
        selected_tools=selected_tools,
        tool_labels=tool_labels or selected_tools,
        tool_snippets=tool_snippets,
        prompt_guidelines=prompt_guidelines,
        custom_prompt=custom_prompt,
        append_system_prompt=append_system_prompt,
        context_files=context_files,
    )
