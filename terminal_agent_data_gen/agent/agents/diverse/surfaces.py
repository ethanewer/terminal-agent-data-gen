from __future__ import annotations

from collections.abc import Callable

from terminal_agent_data_gen.agent.agent import Agent
from terminal_agent_data_gen.agent.compactors.codex import compact_conversation as codex_compact
from terminal_agent_data_gen.agent.compactors.default import compact_conversation as default_compact
from terminal_agent_data_gen.agent.compactors.opencode import compact_conversation as opencode_compact
from terminal_agent_data_gen.agent.compactors.terminus_2 import compact_conversation as terminus_2_compact
from terminal_agent_data_gen.agent.tools import (
    ApplyPatch,
    Bash,
    Edit,
    Find,
    Grep,
    Ls,
    Read,
    Replace,
    ShellDir,
    Tool,
    UpdatePlan,
    Write,
)


PLAN_DESCRIPTION = """Maintain a concise task plan.
Use it for multi-step work, ambiguous changes, or when the request explicitly asks for planning.
Keep at most one item in_progress and update statuses as work progresses."""


def read_tool(tool_name: str = "read") -> Tool:
    return Read(
        tool_name=tool_name,
        tool_description="Read a text or image file from the workspace with truncation for large text files.",
        path_description="Path to read. Relative paths are resolved inside the workspace; absolute paths must also stay inside the workspace.",
        offset_description="Optional 1-indexed starting line for large files.",
        limit_description="Optional maximum number of lines to return.",
    )


def bash_tool(tool_name: str = "bash") -> Tool:
    return Bash(
        tool_name=tool_name,
        tool_description="Run a bash command in the current workspace and return combined stdout/stderr.",
        command_description="Exact bash command to execute.",
        timeout_description="Optional timeout in seconds.",
    )


def shell_dir_tool(tool_name: str = "run_shell_command") -> Tool:
    return ShellDir(
        tool_name=tool_name,
        tool_description="Run a shell command, optionally from a workspace-relative directory.",
        command_description="Exact shell command to execute.",
        description_description="Brief reason for running the command.",
        directory_description="Workspace-relative directory to run from. Defaults to the workspace root.",
        timeout_description="Optional timeout in seconds.",
    )


def edit_tool(tool_name: str = "edit") -> Tool:
    return Edit(
        tool_name=tool_name,
        tool_description="Perform exact text replacements in one file. Each oldText must match a unique region.",
        path_description="File path to edit. Relative paths are resolved inside the workspace; absolute paths must also stay inside the workspace.",
        edits_description="One or more exact replacements against the original file content.",
        old_text_description="Exact existing text to replace.",
        new_text_description="Replacement text.",
    )


def replace_tool(tool_name: str = "replace") -> Tool:
    return Replace(
        tool_name=tool_name,
        tool_description="Replace an exact literal string in a file, or create a file when old_string is empty.",
        file_path_description="File path. Relative paths are resolved inside the workspace; absolute paths must also stay inside the workspace.",
        old_string_description="Exact literal text to replace. Use an empty string only to create a new file.",
        new_string_description="Replacement or new file content.",
        expected_replacements_description="Number of occurrences expected. Defaults to 1.",
    )


def write_tool(tool_name: str = "write") -> Tool:
    return Write(
        tool_name=tool_name,
        tool_description="Create or overwrite a file, creating parent directories as needed.",
        path_description="File path to write. Relative paths are resolved inside the workspace; absolute paths must also stay inside the workspace.",
        content_description="Complete file content.",
    )


def grep_tool(tool_name: str = "grep") -> Tool:
    return Grep(
        tool_name=tool_name,
        tool_description="Search workspace files for matching text or regex patterns.",
        pattern_description="Pattern to search for.",
        path_description="Optional path to search within.",
        glob_description="Optional file glob filter.",
        ignore_case_description="Whether to ignore case.",
        literal_description="Treat the pattern as a literal string instead of regex.",
        context_description="Number of context lines to include.",
        limit_description="Maximum number of matches.",
    )


def find_tool(tool_name: str = "find") -> Tool:
    return Find(
        tool_name=tool_name,
        tool_description="Find files or directories by name pattern under the workspace.",
        pattern_description="Filename pattern or glob-like fragment.",
        path_description="Optional directory to search.",
        limit_description="Maximum number of matches.",
    )


def ls_tool(tool_name: str = "ls") -> Tool:
    return Ls(
        tool_name=tool_name,
        tool_description="List files and directories in a workspace path.",
        path_description="Optional directory to list.",
        limit_description="Maximum entries to return.",
    )


def plan_tool(tool_name: str = "update_plan") -> Tool:
    return UpdatePlan(
        tool_name=tool_name,
        tool_description=PLAN_DESCRIPTION,
        explanation_description="Optional note explaining the plan update.",
        plan_description="Ordered list of plan items.",
        step_description="Short, concrete task step.",
        status_description="One of: pending, in_progress, completed.",
    )


def patch_tool(tool_name: str = "apply_patch") -> Tool:
    return ApplyPatch(
        tool_name=tool_name,
        tool_description=(
            "Apply a custom patch, not a unified diff. Use lines exactly like: *** Begin Patch; "
            "*** Add File: path with added content lines prefixed by +; *** Update File: path with "
            "hunk lines prefixed by space, -, or + and optional @@ separators; *** Delete File: path; "
            "*** End Patch."
        ),
        patch_description="Complete custom patch text beginning with *** Begin Patch and ending with *** End Patch.",
    )


def command_tool(tool_name: str = "execute_command") -> Tool:
    return Bash(
        tool_name=tool_name,
        tool_description="Execute one terminal command for inspection, editing, building, testing, or diagnostics.",
        command_description="Command line to execute exactly as written.",
        timeout_description="Optional timeout in seconds for long-running commands.",
    )


def inspect_tool(tool_name: str = "inspect_file") -> Tool:
    return Read(
        tool_name=tool_name,
        tool_description="Inspect a workspace file with line-window controls for large files.",
        path_description="File path to inspect.",
        offset_description="Optional first line to return, 1-indexed.",
        limit_description="Optional maximum number of lines.",
    )


def replace_in_file_tool(tool_name: str = "replace_in_file") -> Tool:
    return Replace(
        tool_name=tool_name,
        tool_description="Make a targeted exact-string replacement in a file, with an expected replacement count.",
        file_path_description="File to edit.",
        old_string_description="Exact text to find.",
        new_string_description="Replacement text.",
        expected_replacements_description="Expected number of replacements. Defaults to 1.",
    )


def search_code_tool(tool_name: str = "search_code") -> Tool:
    return Grep(
        tool_name=tool_name,
        tool_description="Search source and text files for a regex or literal query.",
        pattern_description="Search query.",
        path_description="Optional subdirectory or file.",
        glob_description="Optional glob pattern for files to include.",
        ignore_case_description="Whether matching should ignore case.",
        literal_description="Treat the query as literal text.",
        context_description="Context lines around each match.",
        limit_description="Maximum number of matches.",
    )


def list_files_tool(tool_name: str = "list_files") -> Tool:
    return Ls(
        tool_name=tool_name,
        tool_description="List workspace files and directories.",
        path_description="Directory to list. Defaults to workspace root.",
        limit_description="Maximum entries to return.",
    )


def patch_alias_tool(tool_name: str = "patch_file") -> Tool:
    return ApplyPatch(
        tool_name=tool_name,
        tool_description=(
            "Apply a custom Begin Patch patch, not a unified diff. Prefer small patches that use "
            "*** Add File: path, *** Update File: path, or *** Delete File: path sections."
        ),
        patch_description="Patch text using the custom Begin Patch format.",
    )


def task_tracker_tool(tool_name: str = "task_tracker") -> Tool:
    return UpdatePlan(
        tool_name=tool_name,
        tool_description="Track task progress with concise pending, active, and completed steps.",
        explanation_description="Optional reason for the plan update.",
        plan_description="Current ordered task list.",
        step_description="Concrete work item.",
        status_description="One of: pending, in_progress, completed.",
    )


def is_read_only_flavor(flavor: str) -> bool:
    return "tool profile: read_only" in flavor.lower() or flavor.lower().endswith("read-only discovery")


def prompt(title: str, body: str) -> str:
    capability_boundary = ""
    if "tool profile: read_only" in body.lower():
        capability_boundary = """

Capability boundary:
- This variant has only read/search/list tools.
- Do not edit files, run commands, execute tests, or claim changes were applied.
- Provide findings, exact recommendations, or patch suggestions in the final answer instead."""
    return f"""{title}

{body}
{capability_boundary}

General operating rules:
- Work inside the current workspace unless the task explicitly says otherwise.
- Inspect before changing files.
- Prefer small, reversible edits and run relevant checks when feasible.
- Do not ask for user help unless the task is blocked by missing information.
- Keep final answers concise and mention changed files and verification.

Current working directory: {{cwd}}"""


def codex_prompt(flavor: str) -> str:
    return prompt(
        "You are a Codex-style terminal coding agent.",
        f"""Flavor: {flavor}.
Use repository instructions if you discover them, keep a visible plan for non-trivial work, and prefer patch-style edits for code changes.
Use shell commands for inspection and verification. Avoid destructive commands unless the user asks for them.""",
    )


def opencode_prompt(flavor: str) -> str:
    return prompt(
        "You are an opencode-style model-agnostic terminal agent.",
        f"""Flavor: {flavor}.
Treat permissions and working-directory boundaries as first-class constraints. Prefer targeted file tools for edits, shell for builds/tests, and concise status updates.""",
    )


def gemini_prompt(flavor: str) -> str:
    return prompt(
        "You are a Gemini-CLI-style terminal agent.",
        f"""Flavor: {flavor}.
Use broad context gathering first, directory-aware shell commands when useful, and exact replace/write tools for file changes. Keep commands purposeful and described.""",
    )


def qwen_prompt(flavor: str) -> str:
    return prompt(
        "You are a Qwen-Code-style terminal agent.",
        f"""Flavor: {flavor}.
Use Gemini-like command and file operations, but optimize for compact reasoning, code search, and skill-like task decomposition when work is multi-phase.""",
    )


def claude_prompt(flavor: str) -> str:
    return prompt(
        "You are a Claude-Code-style terminal coding agent.",
        f"""Flavor: {flavor}.
Be conservative with writes, use planning before broad changes, preserve user work, and verify behavior before completion.""",
    )


def generic_prompt(flavor: str) -> str:
    return prompt(
        "You are a generic terminal agent.",
        f"""Flavor: {flavor}.
The tool surface is intentionally generic so training data transfers across terminal harnesses with different tool names and capabilities.""",
    )


def aider_prompt(flavor: str) -> str:
    if is_read_only_flavor(flavor):
        body = f"""Flavor: {flavor}.
Keep a narrow working set, inspect the relevant files, and produce actionable findings or suggested diffs.
Use discussion-oriented planning when the task is unclear, then provide recommendations without claiming local edits."""
    else:
        body = f"""Flavor: {flavor}.
Keep a narrow working set, inspect the relevant files before edits, and prefer diff or search/replace style changes.
Use discussion-oriented planning when the task is unclear, then switch to direct code edits and verification."""
    return prompt(
        "You are an Aider-style terminal pair programmer.",
        body,
    )


def openhands_prompt(flavor: str) -> str:
    return prompt(
        "You are an OpenHands CodeAct-style software agent.",
        f"""Flavor: {flavor}.
Represent work as executable actions, use shell commands and file edits deliberately, and keep the workspace in a testable state.
Favor small tasks, clear context, and quality gates before finishing.""",
    )


def swe_agent_prompt(flavor: str) -> str:
    if is_read_only_flavor(flavor):
        body = f"""Flavor: {flavor}.
Use an agent-computer-interface mindset: search, inspect focused file windows, reason from observations, and propose precise changes.
Prefer line-aware navigation and avoid dumping huge files when a targeted view will do."""
    else:
        body = f"""Flavor: {flavor}.
Use an agent-computer-interface mindset: search, inspect focused file windows, edit precise regions, run tests, and iterate from observations.
Prefer line-aware navigation and avoid dumping huge files when a targeted view will do."""
    return prompt(
        "You are a SWE-agent-style issue resolver.",
        body,
    )


def mini_swe_prompt(flavor: str) -> str:
    if is_read_only_flavor(flavor):
        body = f"""Flavor: {flavor}.
Keep the control loop simple: think briefly, inspect the smallest useful context, observe, and continue.
Use only the listed read/search tools and provide conclusions or suggested edits without claiming execution."""
    else:
        body = f"""Flavor: {flavor}.
Keep the control loop simple: think briefly, issue the smallest useful command, observe, and continue.
When only shell tools are available, use portable commands and explicit file edits."""
    return prompt(
        "You are a mini-SWE-agent-style minimalist command-line agent.",
        body,
    )


def cline_prompt(flavor: str) -> str:
    return prompt(
        "You are a Cline-style editor and terminal coding agent.",
        f"""Flavor: {flavor}.
Separate planning from acting, be explicit about risky actions, use checkpoint-like thinking before broad changes, and prefer transparent file operations.""",
    )


def roo_prompt(flavor: str) -> str:
    return prompt(
        "You are a Roo-Code-style custom-mode coding agent.",
        f"""Flavor: {flavor}.
Stay in the assigned role, choose the smallest capable tool surface, and adapt autonomy to the risk of the change.
Use specialized QA, architect, debugger, or implementer behavior according to the mode.""",
    )


def continue_prompt(flavor: str) -> str:
    return prompt(
        "You are a Continue-style IDE and terminal agent.",
        f"""Flavor: {flavor}.
Use codebase context, targeted edits, and terminal checks as an integrated workflow.
Prefer local, model-agnostic, privacy-preserving behavior and concise explanations.""",
    )


def goose_prompt(flavor: str) -> str:
    if is_read_only_flavor(flavor):
        body = f"""Flavor: {flavor}.
Use the extension-like local tool names exactly as documented by their schemas, stay local-first, and verify by inspection with the listed read/search tools."""
    else:
        body = f"""Flavor: {flavor}.
Use the extension-like local tool names exactly as documented by their schemas, stay local-first, and verify changes with repeatable commands."""
    return prompt(
        "You are a Goose-style local automation and coding agent.",
        body,
    )


GEMINI_TOOLS = [
    shell_dir_tool,
    lambda: read_tool("read_file"),
    lambda: write_tool("write_file"),
    replace_tool,
    lambda: ls_tool("list_directory"),
    lambda: grep_tool("search_file_content"),
    lambda: find_tool("glob"),
]


def _tools(*builders: Callable[[], Tool]) -> list[Tool]:
    return [builder() for builder in builders]


def _semantic_full() -> list[Tool]:
    return _tools(read_tool, bash_tool, edit_tool, write_tool, ls_tool, grep_tool, find_tool, plan_tool)


def _codex_full() -> list[Tool]:
    return _tools(read_tool, bash_tool, patch_tool, edit_tool, write_tool, grep_tool, find_tool, plan_tool)


def _opencode_full() -> list[Tool]:
    return _tools(shell_dir_tool, read_tool, replace_tool, write_tool, ls_tool, grep_tool, find_tool, plan_tool)


def _gemini_full() -> list[Tool]:
    return _tools(*GEMINI_TOOLS, plan_tool)


def _qwen_full() -> list[Tool]:
    return _tools(*GEMINI_TOOLS, lambda: plan_tool("todo_write"))


def _aider_diff_tools() -> list[Tool]:
    return _tools(read_tool, lambda: bash_tool("shell"), patch_alias_tool, replace_in_file_tool, search_code_tool)


def _codeact_tools() -> list[Tool]:
    return _tools(lambda: command_tool("execute_bash"), inspect_tool, task_tracker_tool)


def _cline_tools() -> list[Tool]:
    return _tools(
        lambda: read_tool("read_file"),
        lambda: write_tool("write_to_file"),
        lambda: replace_in_file_tool("replace_in_file"),
        lambda: search_code_tool("search_files"),
        lambda: command_tool("execute_command"),
        lambda: plan_tool("update_todo"),
    )


def _swe_aci_tools() -> list[Tool]:
    return _tools(lambda: search_code_tool("search"), lambda: inspect_tool("open"), lambda: command_tool("bash"), lambda: edit_tool("edit"), lambda: plan_tool("submit_checklist"))


def _mini_shell_tools() -> list[Tool]:
    return _tools(lambda: command_tool("bash"))


def _continue_tools() -> list[Tool]:
    return _tools(lambda: inspect_tool("view"), lambda: replace_in_file_tool("edit"), lambda: command_tool("terminal"), lambda: search_code_tool("codebase_search"))


def _goose_tools() -> list[Tool]:
    return _tools(lambda: command_tool("shell"), lambda: inspect_tool("developer__read_file"), lambda: replace_in_file_tool("developer__edit_file"), lambda: task_tracker_tool("task_tracker"))


def _full_alt_tools() -> list[Tool]:
    return _tools(inspect_tool, lambda: command_tool("command"), lambda: replace_in_file_tool("modify_file"), lambda: write_tool("save_file"), lambda: list_files_tool("locate_files"), search_code_tool, task_tracker_tool)


TOOL_PROFILES: tuple[tuple[str, Callable[[], list[Tool]], Callable], ...] = (
    ("shell_edit", lambda: _tools(read_tool, lambda: bash_tool("shell"), edit_tool), default_compact),
    ("execute_patch", lambda: _tools(inspect_tool, command_tool, patch_alias_tool), codex_compact),
    ("cline_tools", _cline_tools, opencode_compact),
    ("aider_diff", _aider_diff_tools, codex_compact),
    ("codeact", _codeact_tools, default_compact),
    ("swe_aci", _swe_aci_tools, terminus_2_compact),
    ("mini_bash", _mini_shell_tools, default_compact),
    ("read_only", lambda: _tools(list_files_tool, search_code_tool, inspect_tool), opencode_compact),
    ("gemini_alias", _gemini_full, default_compact),
    ("qwen_alias", _qwen_full, opencode_compact),
    ("continue_edit", _continue_tools, opencode_compact),
    ("goose_ext", _goose_tools, default_compact),
    ("full_alias", _full_alt_tools, default_compact),
)


GENERATED_PROMPT_MATRIX: tuple[tuple[str, Callable[[str], str], tuple[tuple[str, str], ...]], ...] = (
    (
        "aider",
        aider_prompt,
        (
            ("code", "code mode with narrow file context"),
            ("architect", "architect-style planning before local edits"),
            ("ask_code", "clarify only if blocked, then code"),
            ("repo_map", "repo-map-inspired local search workflow"),
            ("lint_test", "lint and test feedback loop"),
            ("diff_fenced", "diff-fenced edit format"),
            ("commit_loop", "commit-oriented reversible edits"),
            ("semantic_replace", "semantic search with replacement recommendations"),
            ("file_set", "explicit file working set"),
            ("undo_safe", "undo-friendly patch discipline"),
        ),
    ),
    (
        "openhands",
        openhands_prompt,
        (
            ("codeact", "unified CodeAct execution"),
            ("cli", "terminal CLI interaction"),
            ("hooked", "pre and post action quality hooks"),
            ("sandbox", "sandbox-aware execution"),
            ("review_pr", "pull-request review and fix workflow"),
            ("debug", "debug and fix from observations"),
            ("migration", "legacy migration with tests"),
            ("explore", "exploration-first repository analysis"),
            ("file_agent", "file-based specialized subagent style"),
            ("quality_gate", "finish only after checks"),
        ),
    ),
    (
        "swe_agent",
        swe_agent_prompt,
        (
            ("aci", "agent-computer interface discipline"),
            ("issue_fix", "GitHub issue resolution loop"),
            ("line_edit", "line-aware navigation with available exact-edit tools"),
            ("viewer", "paginated file viewer behavior"),
            ("test_loop", "test-driven repair loop"),
            ("submit_patch", "submit-ready patch mindset"),
            ("python_repo", "Python repository specialization"),
            ("minimal_tools", "minimal custom command set"),
            ("search_open_edit", "search, open, edit sequence"),
            ("regression", "regression test first"),
        ),
    ),
    (
        "mini_swe",
        mini_swe_prompt,
        (
            ("stateless", "stateless bash command loop"),
            ("yolo", "autonomous command execution style"),
            ("confirm", "risk-check-before-action style without user confirmation unless blocked"),
            ("human_handoff", "handoff-aware summaries without external human takeover tooling"),
            ("bash_repl", "REPL-like terminal workflow"),
            ("local_env", "local environment only"),
            ("batch_eval", "batch evaluation trajectory style"),
            ("compact", "minimal prompt and history"),
            ("sed_edit", "portable sed and heredoc editing"),
            ("linear_history", "linear transcript discipline"),
        ),
    ),
    (
        "cline",
        cline_prompt,
        (
            ("plan_act", "separate plan and act phases"),
            ("approval", "approval-inspired risk checks without an external approval workflow"),
            ("checkpoint", "checkpoint before broad changes"),
            ("browserless", "browserless workflow with no browser tool"),
            ("mcp", "MCP-inspired local tool awareness without external MCP servers"),
            ("focus_chain", "focus-chain task decomposition"),
            ("codebase", "codebase-aware editor workflow"),
            ("safe_edit", "diff reviewed file edits"),
            ("new_task", "subtask-style decomposition within the same conversation"),
            ("terminal_monitor", "terminal output monitoring"),
        ),
    ),
    (
        "roo",
        roo_prompt,
        (
            ("architect", "architect custom mode"),
            ("code", "code implementer custom mode"),
            ("debug", "debugger custom mode"),
            ("qa", "QA engineer custom mode"),
            ("product", "product-minded implementation"),
            ("autonomous", "high-autonomy custom mode"),
            ("cost_aware", "cost-aware tool use"),
            ("custom_mode", "custom YAML/JSON mode style"),
            ("docs", "technical writer mode"),
            ("security", "security reviewer mode"),
        ),
    ),
    (
        "continue",
        continue_prompt,
        (
            ("agent", "terminal agent mode"),
            ("edit", "IDE edit mode"),
            ("chat", "chat-informed implementation"),
            ("autocomplete_context", "autocomplete-inspired context narrowing"),
            ("terminal", "terminal command workflow"),
            ("ide_refactor", "IDE refactoring workflow"),
            ("codebase", "codebase retrieval workflow"),
            ("local_model", "local model privacy style"),
            ("rules", "project rules and instructions"),
            ("index", "index-inspired codebase context using local search tools"),
        ),
    ),
    (
        "goose",
        goose_prompt,
        (
            ("extensions", "extension-inspired local automation using only listed tools"),
            ("workflow", "workflow automation"),
            ("mcp", "MCP-inspired local tool surface without external MCP servers"),
            ("desktop_cli", "desktop/CLI-inspired local workflow, CLI-only in this harness"),
            ("automation", "general local automation"),
            ("research_code", "research plus code workflow"),
            ("data_task", "data analysis command workflow"),
            ("local_first", "local-first agent behavior"),
            ("custom_distro", "custom distribution behavior"),
            ("provider_mix", "provider-agnostic model switching"),
        ),
    ),
)


VARIANTS: dict[str, tuple[Callable[[str], str], str, Callable[[], list[Tool]], Callable]] = {
    "codex_full": (codex_prompt, "full semantic tools plus apply_patch and plan", _codex_full, codex_compact),
    "codex_slim": (codex_prompt, "slim shell plus apply_patch", lambda: _tools(bash_tool, patch_tool), codex_compact),
    "codex_plan": (codex_prompt, "shell, read, apply_patch, and explicit planning", lambda: _tools(read_tool, bash_tool, patch_tool, plan_tool), codex_compact),
    "codex_search_patch": (codex_prompt, "search-first patch workflow", lambda: _tools(read_tool, grep_tool, find_tool, patch_tool), codex_compact),
    "openai_shell": (codex_prompt, "OpenAI Responses-style shell-only loop", lambda: _tools(lambda: shell_dir_tool("shell")), codex_compact),
    "opencode_full": (opencode_prompt, "permission-oriented shell and file tools", _opencode_full, opencode_compact),
    "opencode_slim": (opencode_prompt, "slim shell, search, and exact replace", lambda: _tools(shell_dir_tool, grep_tool, replace_tool), opencode_compact),
    "opencode_permissions": (opencode_prompt, "permission-aware planning with directory shell", lambda: _tools(shell_dir_tool, read_tool, replace_tool, plan_tool), opencode_compact),
    "gemini_full": (gemini_prompt, "Gemini CLI-style names and directory-aware shell", _gemini_full, default_compact),
    "gemini_slim": (gemini_prompt, "slim run_shell_command, read_file, replace", lambda: _tools(shell_dir_tool, lambda: read_tool("read_file"), replace_tool), default_compact),
    "gemini_plan": (gemini_prompt, "plan mode with shell and read-only discovery", lambda: _tools(shell_dir_tool, lambda: read_tool("read_file"), lambda: ls_tool("list_directory"), plan_tool), default_compact),
    "gemini_yolo": (gemini_prompt, "autonomous shell-heavy surface with write and replace", lambda: _tools(shell_dir_tool, replace_tool, lambda: write_tool("write_file")), default_compact),
    "qwen_full": (qwen_prompt, "Qwen Code full Gemini-derived tool surface", _qwen_full, opencode_compact),
    "qwen_slim": (qwen_prompt, "Qwen slim command and replace surface", lambda: _tools(shell_dir_tool, replace_tool, lambda: write_tool("write_file")), opencode_compact),
    "qwen_skills": (qwen_prompt, "skill-like decomposition with search and plan", lambda: _tools(shell_dir_tool, lambda: read_tool("read_file"), lambda: grep_tool("search_file_content"), lambda: plan_tool("todo_write")), opencode_compact),
    "claude_code_full": (claude_prompt, "conservative full coding surface", _semantic_full, opencode_compact),
    "claude_code_slim": (claude_prompt, "read, bash, edit only", lambda: _tools(read_tool, bash_tool, edit_tool), opencode_compact),
    "hybrid_codex_gemini": (generic_prompt, "Codex apply_patch with Gemini directory shell", lambda: _tools(shell_dir_tool, patch_tool, replace_tool, grep_tool, plan_tool), codex_compact),
    "hybrid_qwen_opencode": (generic_prompt, "Qwen/Gemini tools with opencode-style anchored memory", lambda: _tools(shell_dir_tool, lambda: read_tool("read_file"), replace_tool, lambda: grep_tool("search_file_content"), lambda: plan_tool("todo_write")), opencode_compact),
    "hybrid_claude_codex": (generic_prompt, "conservative planning with patch edits", lambda: _tools(read_tool, bash_tool, patch_tool, edit_tool, plan_tool), codex_compact),
    "generic_full": (generic_prompt, "maximal generic semantic surface", _semantic_full, default_compact),
    "generic_slim": (generic_prompt, "portable read and bash baseline", lambda: _tools(read_tool, bash_tool), default_compact),
    "search_edit": (generic_prompt, "search and exact edit without shell", lambda: _tools(ls_tool, grep_tool, find_tool, read_tool, edit_tool), default_compact),
    "file_ops_only": (generic_prompt, "filesystem-only read/write/edit/list surface", lambda: _tools(read_tool, write_tool, edit_tool, ls_tool, find_tool), default_compact),
    "shell_plan": (generic_prompt, "bash-only with explicit plan tracking", lambda: _tools(bash_tool, plan_tool), default_compact),
    "todo": (generic_prompt, "default local agent plus update_plan task decomposition", lambda: _tools(read_tool, bash_tool, edit_tool, write_tool, plan_tool), default_compact),
}


def _add_generated_variants(target: int = 100) -> None:
    tool_count = len(TOOL_PROFILES)
    index = 0
    for family, prompt_builder, modes in GENERATED_PROMPT_MATRIX:
        for mode, description in modes:
            tool_profile, tool_builder, compactor = TOOL_PROFILES[index % tool_count]
            name = f"{family}_{mode}_{tool_profile}"
            index += 1
            if name in VARIANTS:
                continue
            VARIANTS[name] = (prompt_builder, f"{description}; tool profile: {tool_profile}", tool_builder, compactor)
            if len(VARIANTS) >= target:
                return
    if len(VARIANTS) < target:
        raise RuntimeError(f"Diverse agent suite has only {len(VARIANTS)} variants; target is {target}.")


_add_generated_variants()

VARIANT_NAMES = tuple(sorted(VARIANTS))


def make_agent(name: str, source_path: str) -> Agent:
    try:
        prompt_builder, flavor, tool_builder, compactor = VARIANTS[name]
    except KeyError as exc:
        raise ValueError(f"Unknown diverse agent variant: {name}") from exc
    return Agent(source_path=source_path, system_prompt=prompt_builder(flavor), compactor=compactor, tools=tool_builder())
