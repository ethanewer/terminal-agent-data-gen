from pathlib import Path

import pytest

from terminal_agent_data_gen.config import AppConfig
from terminal_agent_data_gen.dataset import TaskSpec
from terminal_agent_data_gen.agent.agents.bash_only import SYSTEM_PROMPT as BASH_ONLY_SYSTEM_PROMPT
from terminal_agent_data_gen.agent.agents.default import AGENT, SYSTEM_PROMPT, DefaultAgentHarness
from terminal_agent_data_gen.agent.agents.diverse import VARIANT_NAMES
from terminal_agent_data_gen.agent.agents.diverse.todo import AGENT as TODO_AGENT
from terminal_agent_data_gen.agent.agents.diverse.todo import SYSTEM_PROMPT as TODO_SYSTEM_PROMPT
from terminal_agent_data_gen.agent.agents.terminus_2.terminus_json_plain_parser import TerminusJSONPlainParser
from terminal_agent_data_gen.agent.agent import Agent
from terminal_agent_data_gen.agent.compactors._shared import max_summary_tokens
from terminal_agent_data_gen.agent.compactors.default import (
    CompactionContext,
    build_session_context,
    compact_conversation,
    convert_to_llm,
    estimate_context_tokens,
    extract_file_ops_from_message,
    serialize_conversation,
)
from terminal_agent_data_gen.agent.compactors.codex import compact_conversation as codex_compact_conversation
from terminal_agent_data_gen.agent.compactors.opencode import compact_conversation as opencode_compact_conversation
from terminal_agent_data_gen.agent.compactors.terminus_2 import compact_conversation as terminus_2_compact_conversation
from terminal_agent_data_gen.agent.runtime import Runtime, convert_messages_for_openai, parse_usage
from terminal_agent_data_gen.agent.tools import Bash, Read
from terminal_agent_data_gen.runner import _build_harness
from terminal_agent_data_gen.sequence import SequenceLengthError, SequenceLengthValidator


def test_agent_command_uses_local_python_child(tmp_path: Path) -> None:
    command = AGENT._build_command(tmp_path / "input.json")

    assert command[1] == "-m"
    assert command[2] == "terminal_agent_data_gen.agent.runtime"
    assert "--child" in command
    assert "npx" not in command


def test_agent_models_json_points_provider_to_recorder(tmp_path: Path) -> None:
    config = AppConfig.defaults()
    agent_dir = tmp_path / "agent"

    AGENT._write_models_json(config, "http://127.0.0.1:9999", agent_dir)

    data = (agent_dir / "models.json").read_text(encoding="utf-8")
    assert data.count("http://127.0.0.1:9999") == 1
    assert "TERMINAL_AGENT_RECORDER_API_KEY" in data
    assert '"maxTokens": 384000' in data
    assert '"thinkingFormat": "deepseek"' in data


def test_agent_run_environment_isolates_user_paths(tmp_path: Path) -> None:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    real_home = tmp_path / "real-home"
    venv = tmp_path / ".venv"
    real_home.mkdir()
    env = {"HOME": str(real_home), "PATH": f"{real_home}/.local/bin:{venv}/bin:/usr/local/bin:/usr/bin"}

    Agent._isolate_agent_user_environment(env, workspace)

    assert env["HOME"] == str(workspace / ".agent-home")
    assert env["PYTHONUSERBASE"] == str(workspace / ".agent-python-userbase")
    assert env["XDG_CACHE_HOME"] == str(workspace / ".agent-cache")
    assert env["TMPDIR"] == str(workspace / ".agent-tmp")
    assert f"{real_home}/.local/bin" not in env["PATH"].split(":")
    assert f"{venv}/bin" not in env["PATH"].split(":")
    assert env["PATH"].split(":")[:2] == [
        str(workspace / ".agent-python-userbase" / "bin"),
        str(workspace / ".agent-home" / ".local" / "bin"),
    ]


def test_agent_run_environment_removes_host_secrets(tmp_path: Path) -> None:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    env = {
        "HOME": str(tmp_path / "home"),
        "PATH": "/usr/local/bin:/usr/bin",
        "DEEPSEEK_API_KEY": "secret",
        "OPENAI_TOKEN": "secret",
        "AWS_SECRET_ACCESS_KEY": "secret",
        "TERMINAL_AGENT_RECORDER_API_KEY": "record-only",
    }

    Agent._isolate_agent_user_environment(env, workspace)

    assert "DEEPSEEK_API_KEY" not in env
    assert "OPENAI_TOKEN" not in env
    assert "AWS_SECRET_ACCESS_KEY" not in env
    assert env["TERMINAL_AGENT_RECORDER_API_KEY"] == "record-only"


def test_file_tools_reject_paths_outside_workspace(tmp_path: Path) -> None:
    task = _task(tmp_path)
    tools = {tool.name: tool for tool in AGENT.build_tool_definitions(task.workspace_dir)}

    with pytest.raises(ValueError, match="Path escapes workspace"):
        tools["read"].execute({"path": "../outside.txt"})
    with pytest.raises(ValueError, match="Path escapes workspace"):
        tools["write"].execute({"path": "../outside.txt", "content": "nope"})


def test_agent_rollout_metadata_includes_resolved_agent_surface(tmp_path: Path) -> None:
    config = AppConfig.defaults()
    task = _task(tmp_path)

    metadata = DefaultAgentHarness().rollout_metadata(task, config, tmp_path / "rollout")

    assert metadata["tool_names_resolved"] == ["read", "bash", "edit", "write"]
    assert "name" not in metadata["definition"]
    assert "version" not in metadata["definition"]
    assert "allowed_tools" not in metadata["definition"]
    assert "append_system_prompt" not in metadata["definition"]
    assert metadata["source"]["path"].endswith("terminal_agent_data_gen/agent/agents/default.py")
    assert metadata["definition"]["source"]["path"].endswith("terminal_agent_data_gen/agent/agents/default.py")
    assert metadata["definition"]["source"]["content_sha256"]
    assert metadata["definition"]["compactor"] == "terminal_agent_data_gen.agent.compactors.default.compact_conversation"
    assert [tool["name"] for tool in metadata["definition"]["tools"]] == ["read", "bash", "edit", "write"]
    assert [tool["function"]["name"] for tool in metadata["tools_resolved"]] == ["read", "bash", "edit", "write"]
    system_prompt = metadata["system_prompt_resolved"]
    assert system_prompt == SYSTEM_PROMPT.replace("{cwd}", str(task.workspace_dir))
    assert "You are an expert coding assistant." in system_prompt
    assert f"Current working directory: {task.workspace_dir}" in system_prompt
    assert "Project Context" not in system_prompt
    assert "Current date:" not in system_prompt
    assert "Pi documentation" not in system_prompt
    assert "{cwd}" not in system_prompt


def test_agent_config_can_override_compactor() -> None:
    config = AppConfig.defaults()
    config.agent.compactor = "terminal_agent_data_gen.agent.compactors.codex.compact_conversation"

    configured = AGENT.configured(config.agent)

    assert configured.compactor is codex_compact_conversation


def test_bash_only_agent_rollout_metadata_has_only_bash_tool(tmp_path: Path) -> None:
    config = AppConfig.defaults()
    config.agent.path = "terminal_agent_data_gen/agent/agents/bash_only.py"
    task = _task(tmp_path)

    metadata = _build_harness(config).rollout_metadata(task, config, tmp_path / "rollout")

    assert metadata["tool_names_resolved"] == ["bash"]
    assert metadata["source"]["path"].endswith("terminal_agent_data_gen/agent/agents/bash_only.py")
    assert metadata["definition"]["source"]["path"].endswith("terminal_agent_data_gen/agent/agents/bash_only.py")
    assert [tool["name"] for tool in metadata["definition"]["tools"]] == ["bash"]
    assert [tool["function"]["name"] for tool in metadata["tools_resolved"]] == ["bash"]
    system_prompt = metadata["system_prompt_resolved"]
    assert system_prompt == BASH_ONLY_SYSTEM_PROMPT.replace("{cwd}", str(task.workspace_dir))
    assert "Bash is your only tool." in system_prompt
    assert "- read:" not in system_prompt
    assert "- edit:" not in system_prompt
    assert "- write:" not in system_prompt
    assert f"Current working directory: {task.workspace_dir}" in system_prompt
    assert "{cwd}" not in system_prompt


def test_todo_agent_rollout_metadata_has_default_tools_and_update_plan(tmp_path: Path) -> None:
    config = AppConfig.defaults()
    config.agent.path = "terminal_agent_data_gen/agent/agents/diverse/todo.py"
    task = _task(tmp_path)

    metadata = _build_harness(config).rollout_metadata(task, config, tmp_path / "rollout")

    assert metadata["tool_names_resolved"] == ["read", "bash", "edit", "write", "update_plan"]
    assert metadata["source"]["path"].endswith("terminal_agent_data_gen/agent/agents/diverse/todo.py")
    assert metadata["definition"]["source"]["path"].endswith("terminal_agent_data_gen/agent/agents/diverse/todo.py")
    assert [tool["name"] for tool in metadata["definition"]["tools"]] == ["read", "bash", "edit", "write", "update_plan"]
    assert [tool["function"]["name"] for tool in metadata["tools_resolved"]] == ["read", "bash", "edit", "write", "update_plan"]
    update_plan = metadata["tools_resolved"][-1]["function"]
    assert "Complex multistep tasks" in update_plan["description"]
    assert "Few-shot examples" in update_plan["description"]
    assert "Run the build and fix any type errors" in update_plan["description"]
    assert update_plan["parameters"]["properties"]["plan"]["description"] == "The list of steps"
    assert update_plan["parameters"]["properties"]["explanation"]["description"] == "Optional explanation for creating or changing the plan"
    status = update_plan["parameters"]["properties"]["plan"]["items"]["properties"]["status"]
    assert status["enum"] == ["pending", "in_progress", "completed"]
    assert status["description"] == "One of: pending, in_progress, completed"
    system_prompt = metadata["system_prompt_resolved"]
    assert system_prompt == TODO_SYSTEM_PROMPT.replace("{cwd}", str(task.workspace_dir))
    assert "Task decomposition:" in system_prompt
    assert "Use update_plan for non-trivial" in system_prompt
    assert "Todo examples:" in system_prompt
    assert "User asks for a dark mode toggle" in system_prompt
    assert "High-quality plan examples:" in system_prompt
    assert f"Current working directory: {task.workspace_dir}" in system_prompt
    assert "{cwd}" not in system_prompt


def test_diverse_agent_variants_are_path_loadable(tmp_path: Path) -> None:
    config = AppConfig.defaults()
    task = _task(tmp_path)

    assert len(VARIANT_NAMES) == 100
    assert "todo" in VARIANT_NAMES
    assert any(name.startswith("aider_") for name in VARIANT_NAMES)
    assert any(name.startswith("openhands_") for name in VARIANT_NAMES)
    assert any(name.startswith("swe_agent_") for name in VARIANT_NAMES)
    assert any(name.startswith("mini_swe_") for name in VARIANT_NAMES)
    assert any(name.startswith("cline_") for name in VARIANT_NAMES)
    assert any(name.startswith("roo_") for name in VARIANT_NAMES)
    assert any(name.startswith("continue_") for name in VARIANT_NAMES)
    assert any(name.startswith("goose_") for name in VARIANT_NAMES)

    loaded: dict[str, list[str]] = {}
    for variant in VARIANT_NAMES:
        config.agent.path = f"terminal_agent_data_gen/agent/agents/diverse/{variant}.py"
        metadata = _build_harness(config).rollout_metadata(task, config, tmp_path / f"rollout-{variant}")
        loaded[variant] = metadata["tool_names_resolved"]
        assert metadata["source"]["path"].endswith(f"terminal_agent_data_gen/agent/agents/diverse/{variant}.py")
        assert "{cwd}" not in metadata["system_prompt_resolved"]

    assert loaded["codex_full"] == ["read", "bash", "apply_patch", "edit", "write", "grep", "find", "update_plan"]
    assert loaded["gemini_full"] == [
        "run_shell_command",
        "read_file",
        "write_file",
        "replace",
        "list_directory",
        "search_file_content",
        "glob",
        "update_plan",
    ]
    assert loaded["qwen_full"][-1] == "todo_write"
    assert loaded["openai_shell"] == ["shell"]
    assert loaded["file_ops_only"] == ["read", "write", "edit", "ls", "find"]


def test_diverse_shell_dir_and_replace_tools_execute(tmp_path: Path) -> None:
    config = AppConfig.defaults()
    config.agent.path = "terminal_agent_data_gen/agent/agents/diverse/gemini_slim.py"
    task = _task(tmp_path)
    metadata = _build_harness(config).rollout_metadata(task, config, tmp_path / "rollout")
    assert metadata["tool_names_resolved"] == ["run_shell_command", "read_file", "replace"]
    agent = Agent.from_dict(metadata["definition"])
    tools = {tool.name: tool for tool in agent.build_tool_definitions(task.workspace_dir)}
    subdir = task.workspace_dir / "subdir"
    subdir.mkdir()

    shell_result = tools["run_shell_command"].execute({"command": "pwd", "directory": "subdir"})
    assert shell_result["content"][0]["text"].strip() == str(subdir)

    (task.workspace_dir / "a.txt").write_text("alpha\nbeta\n", encoding="utf-8")
    replace_result = tools["replace"].execute(
        {"file_path": "a.txt", "old_string": "beta", "new_string": "gamma", "expected_replacements": 1}
    )
    assert replace_result["content"][0]["text"] == "Successfully replaced 1 occurrence(s) in a.txt."
    assert (task.workspace_dir / "a.txt").read_text(encoding="utf-8") == "alpha\ngamma\n"


def test_new_patch_and_replace_tool_implementations(tmp_path: Path) -> None:
    config = AppConfig.defaults()
    config.agent.path = "terminal_agent_data_gen/agent/agents/diverse/hybrid_codex_gemini.py"
    task = _task(tmp_path)
    harness = _build_harness(config)
    definition = harness.rollout_metadata(task, config, tmp_path / "rollout")["definition"]
    agent = Agent.from_dict(definition)
    tools = {tool.name: tool for tool in agent.build_tool_definitions(task.workspace_dir)}

    replace_result = tools["replace"].execute({"file_path": "created.txt", "old_string": "", "new_string": "one\ntwo\n"})
    assert replace_result["content"][0]["text"] == "Successfully created created.txt"

    patch_result = tools["apply_patch"].execute(
        {
            "patch": "\n".join(
                [
                    "*** Begin Patch",
                    "*** Update File: created.txt",
                    "@@",
                    " one",
                    "-two",
                    "+three",
                    "*** End Patch",
                ]
            )
        }
    )
    assert patch_result["content"][0]["text"] == "Updated created.txt"
    assert (task.workspace_dir / "created.txt").read_text(encoding="utf-8") == "one\nthree\n"

    (task.workspace_dir / "multi.txt").write_text("one\ntwo\nthree\nfour\n", encoding="utf-8")
    multi_hunk = tools["apply_patch"].execute(
        {
            "patch": "\n".join(
                [
                    "*** Begin Patch",
                    "*** Update File: multi.txt",
                    "@@",
                    " one",
                    "-two",
                    "+TWO",
                    "@@",
                    " three",
                    "-four",
                    "+FOUR",
                    "*** End Patch",
                ]
            )
        }
    )
    assert multi_hunk["content"][0]["text"] == "Updated multi.txt"
    assert (task.workspace_dir / "multi.txt").read_text(encoding="utf-8") == "one\nTWO\nthree\nFOUR\n"


def test_terminus_json_plain_parser_matches_public_shape() -> None:
    parser = TerminusJSONPlainParser()

    result = parser.parse_response(
        'preface {"analysis":"state","plan":"run ls","commands":[{"keystrokes":"ls -la\\n","duration":0.1}],"task_complete":"false"} trailing'
    )

    assert result.error == ""
    assert "Extra text detected before JSON object" in result.warning
    assert result.analysis == "state"
    assert result.plan == "run ls"
    assert result.commands[0].keystrokes == "ls -la\n"
    assert result.commands[0].duration == 0.1
    assert result.is_task_complete is False


def test_terminus_parser_rejects_bad_commands_even_when_complete() -> None:
    parser = TerminusJSONPlainParser()

    result = parser.parse_response('{"analysis":"done","plan":"finish","commands":[{"duration":0.1}],"task_complete":true}')

    assert "missing required 'keystrokes'" in result.error
    assert result.is_task_complete is False


def test_terminus_2_harness_metadata_is_mono_tool(tmp_path: Path) -> None:
    config = AppConfig.defaults()
    config.agent.path = "terminal_agent_data_gen/agent/agents/terminus_2/__init__.py"
    config.agent.extra_args = ["--max-turns", "3"]
    task = _task(tmp_path)

    harness = _build_harness(config)
    metadata = harness.rollout_metadata(task, config, tmp_path / "rollout")

    assert metadata["parser"] == "json"
    assert metadata["tool_names_resolved"] == ["tmux_keystrokes"]
    assert metadata["tools_resolved"] == []
    assert metadata["max_turns"] == 3
    assert "Task Description:" in metadata["prompt_template"]


def test_runtime_records_prepared_tool_arguments_and_kind(tmp_path: Path) -> None:
    config = AppConfig.defaults()
    task = _task(tmp_path)
    runtime = Runtime(task, config, "http://127.0.0.1:9", tmp_path / "agent", tmp_path / "sessions")
    try:
        assistant = {
            "role": "assistant",
            "content": [
                {
                    "type": "toolCall",
                    "id": "call_edit",
                    "name": "edit",
                    "arguments": {"path": "a.txt", "oldText": "old", "newText": "new"},
                }
            ],
        }
        normalized = runtime._normalize_assistant_tool_calls(assistant)
    finally:
        runtime.close()

    block = normalized["content"][0]
    assert block["toolKind"] == "edit"
    assert block["arguments"] == {"path": "a.txt", "edits": [{"oldText": "old", "newText": "new"}]}


def test_compactor_file_ops_use_tool_kind_for_aliases() -> None:
    file_ops = {"read": set(), "written": set(), "edited": set()}
    message = {
        "role": "assistant",
        "content": [
            {"type": "toolCall", "name": "read_file", "toolKind": "read", "arguments": {"path": "src/a.py"}},
            {
                "type": "toolCall",
                "name": "developer__edit_file",
                "toolKind": "replace",
                "arguments": {"file_path": "src/b.py", "old_string": "x", "new_string": "y"},
            },
            {"type": "toolCall", "name": "save_file", "toolKind": "write", "arguments": {"path": "src/c.py", "content": "c"}},
            {
                "type": "toolCall",
                "name": "patch_file",
                "toolKind": "apply_patch",
                "arguments": {"patch": "*** Begin Patch\n*** Update File: src/d.py\n@@\n-old\n+new\n*** End Patch"},
            },
        ],
    }

    extract_file_ops_from_message(message, file_ops)

    assert file_ops["read"] == {"src/a.py"}
    assert file_ops["written"] == {"src/c.py"}
    assert file_ops["edited"] == {"src/b.py", "src/d.py"}


def test_agent_chat_payload_matches_default_model_surface(tmp_path: Path) -> None:
    config = AppConfig.defaults()
    config.model.thinking_enabled = True
    config.model.reasoning_effort = "xhigh"
    task = _task(tmp_path)
    agent = Runtime(task, config, "http://127.0.0.1:9", tmp_path / "agent", tmp_path / "sessions")
    try:
        payload = agent._build_chat_payload(
            [{"role": "user", "content": [{"type": "text", "text": "hello"}], "timestamp": 1}],
            agent.system_prompt,
            agent.tools,
        )
    finally:
        agent.close()

    assert payload["model"] == "deepseek-v4-flash"
    assert payload["stream"] is False
    assert payload["store"] is False
    assert payload["max_completion_tokens"] == 32000
    assert payload["thinking"] == {"type": "enabled"}
    assert payload["reasoning_effort"] == "max"
    assert payload["messages"][0]["role"] == "system"
    system = payload["messages"][0]["content"]
    assert "You are an expert coding assistant." in system
    assert f"Current working directory: {task.workspace_dir}" in system
    assert "Project Context" not in system
    assert "Current date:" not in system
    assert "Pi documentation" not in system
    assert "{tools_list}" not in system
    assert "{guidelines}" not in system
    assert [tool["function"]["name"] for tool in payload["tools"]] == ["read", "bash", "edit", "write"]
    assert payload["tools"][0]["function"]["description"].startswith("Read the contents of a file.")
    assert payload["parallel_tool_calls"] is False


def test_agent_chat_payload_caps_completion_to_sequence_budget(tmp_path: Path) -> None:
    config = AppConfig.defaults()
    config.model.max_tokens = 100
    config.model.tokenizer_id = "fake-tokenizer"
    config.model.max_sequence_length = 10
    task = _task(tmp_path)
    agent = Runtime(task, config, "http://127.0.0.1:9", tmp_path / "agent", tmp_path / "sessions")
    agent.sequence_validator = SequenceLengthValidator("fake-tokenizer", 10, tokenizer=_CharTokenizer())
    try:
        payload = agent._build_chat_payload(
            [{"role": "user", "content": [{"type": "text", "text": "abcd"}], "timestamp": 1}],
            "",
            [],
        )
    finally:
        agent.close()

    assert payload["max_completion_tokens"] == 5


def test_agent_chat_payload_rejects_prompt_over_sequence_budget(tmp_path: Path) -> None:
    config = AppConfig.defaults()
    config.model.max_tokens = 100
    config.model.tokenizer_id = "fake-tokenizer"
    config.model.max_sequence_length = 10
    task = _task(tmp_path)
    agent = Runtime(task, config, "http://127.0.0.1:9", tmp_path / "agent", tmp_path / "sessions")
    agent.sequence_validator = SequenceLengthValidator("fake-tokenizer", 10, tokenizer=_CharTokenizer())
    try:
        with pytest.raises(SequenceLengthError):
            agent._build_chat_payload(
                [{"role": "user", "content": [{"type": "text", "text": "abcdefghij"}], "timestamp": 1}],
                "",
                [],
            )
    finally:
        agent.close()


def test_config_allowed_tools_filters_default_tool_list(tmp_path: Path) -> None:
    config = AppConfig.defaults()
    config.agent.allowed_tools = ["read", "write"]
    task = _task(tmp_path)
    agent = Runtime(task, config, "http://127.0.0.1:9", tmp_path / "agent", tmp_path / "sessions")
    try:
        payload = agent._build_chat_payload(
            [{"role": "user", "content": [{"type": "text", "text": "hello"}], "timestamp": 1}],
            agent.system_prompt,
            agent.tools,
        )
    finally:
        agent.close()

    assert [tool["function"]["name"] for tool in payload["tools"]] == ["read", "write"]
    system = payload["messages"][0]["content"]
    assert "- read: Read file contents" in system
    assert "- write: Create or overwrite files" in system
    assert "- bash: Execute bash commands" in system


def test_agent_definition_customizes_prompt_tools_and_descriptions(tmp_path: Path) -> None:
    config = AppConfig.defaults()
    config.agent.system_prompt = "Custom terminal agent prompt."
    config.agent.allowed_tools = ["read"]
    config.agent.tool_descriptions = {"read": "Custom read tool description."}
    config.agent.tool_parameter_descriptions = {"read": {"path": "Custom read path description."}}
    task = _task(tmp_path)
    agent = Runtime(task, config, "http://127.0.0.1:9", tmp_path / "agent", tmp_path / "sessions")
    try:
        payload = agent._build_chat_payload(
            [{"role": "user", "content": [{"type": "text", "text": "hello"}], "timestamp": 1}],
            agent.system_prompt,
            agent.tools,
        )
    finally:
        agent.close()

    assert [tool["function"]["name"] for tool in payload["tools"]] == ["read"]
    assert "Custom terminal agent prompt." in payload["messages"][0]["content"]
    assert "You are an expert coding assistant." not in payload["messages"][0]["content"]
    read_tool = payload["tools"][0]["function"]
    assert read_tool["description"] == "Custom read tool description."
    assert read_tool["parameters"]["properties"]["path"]["description"] == "Custom read path description."


def test_config_can_customize_tool_name(tmp_path: Path) -> None:
    config = AppConfig.defaults()
    config.agent.allowed_tools = ["bash"]
    config.agent.tool_names = {"bash": "shell"}
    config.agent.tool_parameter_descriptions = {"bash": {"command": "Custom command description."}}
    task = _task(tmp_path)
    agent = Runtime(task, config, "http://127.0.0.1:9", tmp_path / "agent", tmp_path / "sessions")
    try:
        payload = agent._build_chat_payload(
            [{"role": "user", "content": [{"type": "text", "text": "hello"}], "timestamp": 1}],
            agent.system_prompt,
            agent.tools,
        )
    finally:
        agent.close()

    assert [tool["function"]["name"] for tool in payload["tools"]] == ["shell"]
    assert payload["tools"][0]["function"]["parameters"]["properties"]["command"]["description"] == "Custom command description."


def test_agent_can_be_defined_with_tool_classes_and_custom_names(tmp_path: Path) -> None:
    config = AppConfig.defaults()
    task = _task(tmp_path)
    definition = Agent(
        system_prompt="Class-defined agent prompt.",
        tools=[
            Bash(
                tool_name="shell",
                tool_description="Custom shell tool description.",
                command_description="Custom command description.",
                timeout_description="Custom timeout description.",
            ),
            Read(
                tool_name="inspect",
                tool_description="Custom inspect tool description.",
                path_description="Custom inspect path description.",
                offset_description="Custom offset description.",
                limit_description="Custom limit description.",
            ),
        ],
    )
    agent = Runtime(
        task,
        config,
        "http://127.0.0.1:9",
        tmp_path / "agent",
        tmp_path / "sessions",
        definition=definition,
    )
    try:
        payload = agent._build_chat_payload(
            [{"role": "user", "content": [{"type": "text", "text": "hello"}], "timestamp": 1}],
            agent.system_prompt,
            agent.tools,
        )
    finally:
        agent.close()

    assert [tool["function"]["name"] for tool in payload["tools"]] == ["shell", "inspect"]
    assert "Class-defined agent prompt." in payload["messages"][0]["content"]
    shell_tool = payload["tools"][0]["function"]
    assert shell_tool["description"] == "Custom shell tool description."
    assert shell_tool["parameters"]["properties"]["command"]["description"] == "Custom command description."
    assert shell_tool["parameters"]["properties"]["timeout"]["description"] == "Custom timeout description."
    inspect_tool = payload["tools"][1]["function"]
    assert inspect_tool["description"] == "Custom inspect tool description."
    assert inspect_tool["parameters"]["properties"]["path"]["description"] == "Custom inspect path description."


def test_single_file_agent_can_be_loaded_from_config_path(tmp_path: Path) -> None:
    agent_file = tmp_path / "custom_agent.py"
    agent_file.write_text(
        "\n".join(
            [
                "from terminal_agent_data_gen.agent.agent import Agent",
                "from terminal_agent_data_gen.agent.tools import Bash",
                "",
                "agent = Agent(",
                "    system_prompt='Single-file agent cwd: {cwd}',",
                "    tools=[",
                "        Bash(",
                "            tool_description='Run a command.',",
                "            command_description='Command text.',",
                "            timeout_description='Timeout seconds.',",
                "        ),",
                "    ],",
                ")",
            ]
        ),
        encoding="utf-8",
    )
    config = AppConfig.defaults()
    config.agent.path = str(agent_file)
    task = _task(tmp_path)

    harness = _build_harness(config)
    metadata = harness.rollout_metadata(task, config, tmp_path / "rollout")

    assert metadata["system_prompt_resolved"] == f"Single-file agent cwd: {task.workspace_dir}"
    assert metadata["tool_names_resolved"] == ["bash"]
    assert metadata["definition"]["source"]["path"] == str(agent_file.resolve())
    assert metadata["definition"]["source"]["content_sha256"]


def test_agent_replays_reasoning_content_for_deepseek_tool_calls(tmp_path: Path) -> None:
    config = AppConfig.defaults()
    task = _task(tmp_path)
    agent = Runtime(task, config, "http://127.0.0.1:9", tmp_path / "agent", tmp_path / "sessions")
    try:
        payload = agent._build_chat_payload(
            [
                {"role": "user", "content": [{"type": "text", "text": "hello"}], "timestamp": 1},
                {
                    "role": "assistant",
                    "content": [
                        {"type": "thinking", "thinking": "reason before tool", "thinkingSignature": "reasoning_content"},
                        {
                            "type": "toolCall",
                            "id": "call_1",
                            "name": "bash",
                            "arguments": {"command": "pwd"},
                        },
                    ],
                    "api": "openai-completions",
                    "provider": "deepseek",
                    "model": "deepseek-v4-flash",
                    "stopReason": "toolUse",
                    "timestamp": 2,
                },
                {
                    "role": "toolResult",
                    "toolCallId": "call_1",
                    "toolName": "bash",
                    "content": [{"type": "text", "text": "/tmp"}],
                    "isError": False,
                    "timestamp": 3,
                },
            ],
            agent.system_prompt,
            agent.tools,
        )
    finally:
        agent.close()

    assistant_message = next(message for message in payload["messages"] if message["role"] == "assistant")
    assert assistant_message["reasoning_content"] == "reason before tool"
    assert assistant_message["tool_calls"][0]["id"] == "call_1"


def test_agent_omits_reasoning_content_for_non_tool_deepseek_turns(tmp_path: Path) -> None:
    config = AppConfig.defaults()
    task = _task(tmp_path)
    agent = Runtime(task, config, "http://127.0.0.1:9", tmp_path / "agent", tmp_path / "sessions")
    try:
        payload = agent._build_chat_payload(
            [
                {"role": "user", "content": [{"type": "text", "text": "hello"}], "timestamp": 1},
                {
                    "role": "assistant",
                    "content": [
                        {"type": "thinking", "thinking": "private no-tool reasoning", "thinkingSignature": "reasoning_content"},
                        {"type": "text", "text": "answer"},
                    ],
                    "stopReason": "stop",
                    "timestamp": 2,
                },
                {"role": "user", "content": [{"type": "text", "text": "next"}], "timestamp": 3},
            ],
            agent.system_prompt,
            agent.tools,
        )
    finally:
        agent.close()

    assistant_message = next(message for message in payload["messages"] if message["role"] == "assistant")
    assert assistant_message["content"] == "answer"
    assert "reasoning_content" not in assistant_message


def test_agent_replays_reasoning_content_for_entire_deepseek_tool_turn(tmp_path: Path) -> None:
    config = AppConfig.defaults()
    task = _task(tmp_path)
    agent = Runtime(task, config, "http://127.0.0.1:9", tmp_path / "agent", tmp_path / "sessions")
    try:
        payload = agent._build_chat_payload(
            [
                {"role": "user", "content": [{"type": "text", "text": "inspect"}], "timestamp": 1},
                {
                    "role": "assistant",
                    "content": [
                        {"type": "thinking", "thinking": "reason before tool", "thinkingSignature": "reasoning_content"},
                        {"type": "toolCall", "id": "call_1", "name": "bash", "arguments": {"command": "pwd"}},
                    ],
                    "stopReason": "toolUse",
                    "timestamp": 2,
                },
                {
                    "role": "toolResult",
                    "toolCallId": "call_1",
                    "toolName": "bash",
                    "content": [{"type": "text", "text": "/tmp"}],
                    "timestamp": 3,
                },
                {
                    "role": "assistant",
                    "content": [
                        {"type": "thinking", "thinking": "reason after tool", "thinkingSignature": "reasoning_content"},
                        {"type": "text", "text": "done"},
                    ],
                    "stopReason": "stop",
                    "timestamp": 4,
                },
                {"role": "user", "content": [{"type": "text", "text": "next"}], "timestamp": 5},
            ],
            agent.system_prompt,
            agent.tools,
        )
    finally:
        agent.close()

    assistant_messages = [message for message in payload["messages"] if message["role"] == "assistant"]
    assert assistant_messages[0]["reasoning_content"] == "reason before tool"
    assert assistant_messages[1]["reasoning_content"] == "reason after tool"


def test_parse_usage_preserves_deepseek_cache_and_reasoning_counts() -> None:
    usage = parse_usage(
        {
            "prompt_tokens": 17,
            "prompt_cache_hit_tokens": 5,
            "prompt_cache_miss_tokens": 12,
            "completion_tokens": 9,
            "total_tokens": 26,
            "completion_tokens_details": {"reasoning_tokens": 4},
        },
        AppConfig.defaults(),
    )

    assert usage["input"] == 12
    assert usage["cacheRead"] == 5
    assert usage["promptTokens"] == 17
    assert usage["output"] == 9
    assert usage["reasoningOutput"] == 4
    assert usage["totalTokens"] == 26


def test_context_estimate_ignores_api_usage_and_non_replayed_reasoning_content() -> None:
    history = [
        {"role": "user", "content": [{"type": "text", "text": "hello"}], "timestamp": 1},
        {
            "role": "assistant",
            "content": [
                {"type": "thinking", "thinking": "x" * 400, "thinkingSignature": "reasoning_content"},
                {"type": "text", "text": "ok"},
            ],
            "usage": {"promptTokens": 100, "input": 100, "output": 101, "reasoningOutput": 100, "totalTokens": 201},
            "stopReason": "stop",
            "timestamp": 2,
        },
    ]

    estimate = estimate_context_tokens(history)

    assert estimate["usageTokens"] == 0
    assert estimate["trailingTokens"] == 3
    assert estimate["tokens"] == 3


def test_agent_tools_execute_with_default_result_text(tmp_path: Path) -> None:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    tools = {tool.name: tool for tool in AGENT.build_tool_definitions(workspace)}

    write_result = tools["write"].execute({"path": "a.txt", "content": "one\ntwo\n"})
    assert write_result["content"][0]["text"] == "Successfully wrote 8 bytes to a.txt"

    read_result = tools["read"].execute({"path": "a.txt"})
    assert read_result["content"][0]["text"] == "one\ntwo\n"

    edit_result = tools["edit"].execute({"path": "a.txt", "edits": [{"oldText": "two", "newText": "three"}]})
    assert edit_result["content"][0]["text"] == "Successfully replaced 1 block(s) in a.txt."
    assert (workspace / "a.txt").read_text(encoding="utf-8") == "one\nthree\n"


def test_update_plan_tool_records_plan_details_and_validates_active_item(tmp_path: Path) -> None:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    tools = {tool.name: tool for tool in TODO_AGENT.build_tool_definitions(workspace)}

    result = tools["update_plan"].execute(
        {
            "explanation": "Implementation needs multiple phases.",
            "plan": [
                {"step": "Inspect agent surface", "status": "completed"},
                {"step": "Add todo tool", "status": "in_progress"},
                {"step": "Run tests", "status": "pending"},
            ],
        }
    )

    assert result["content"][0]["text"] == "Plan updated"
    assert result["details"]["counts"] == {"completed": 1, "in_progress": 1, "pending": 1}
    assert result["details"]["explanation"] == "Implementation needs multiple phases."
    assert result["details"]["plan"][0] == {"step": "Inspect agent surface", "status": "completed"}

    with pytest.raises(ValueError, match="At most one plan item can be in_progress"):
        tools["update_plan"].execute(
            {
                "plan": [
                    {"step": "First active task", "status": "in_progress"},
                    {"step": "Second active task", "status": "in_progress"},
                ]
            }
        )


def test_agent_compaction_serializer_matches_default_format() -> None:
    text = serialize_conversation(
        [
            {
                "role": "assistant",
                "content": [
                    {"type": "thinking", "thinking": "first"},
                    {"type": "thinking", "thinking": "second"},
                    {"type": "toolCall", "name": "write", "arguments": {"path": "x.json", "content": {"a": 1}}},
                ],
            },
            {
                "role": "toolResult",
                "content": [{"type": "text", "text": "one"}, {"type": "text", "text": "two"}],
            },
        ]
    )

    assert "[Assistant thinking]: first\nsecond" in text
    assert 'write(path="x.json", content={"a":1})' in text
    assert "[Tool result]: onetwo" in text


def test_default_compactor_rejects_assistant_tail() -> None:
    history = [{"role": "assistant", "content": [{"type": "text", "text": "done"}]}]
    context = CompactionContext(entries=[], settings={"reserveTokens": 100, "keepRecentTokens": 0}, chat_assistant=_summary_assistant)

    with pytest.raises(ValueError, match="must not end with an assistant message"):
        compact_conversation(history, context)


def test_default_compactor_preserves_non_assistant_tail() -> None:
    user = {"role": "user", "content": [{"type": "text", "text": "inspect"}], "timestamp": 1}
    assistant = {
        "role": "assistant",
        "content": [{"type": "toolCall", "id": "call_1", "name": "read", "arguments": {"path": "a.txt"}}],
        "usage": {"totalTokens": 1000},
        "stopReason": "toolUse",
        "timestamp": 2,
    }
    tool_result = {
        "role": "toolResult",
        "toolCallId": "call_1",
        "toolName": "read",
        "content": [{"type": "text", "text": "contents"}],
        "timestamp": 3,
    }
    history = [user, assistant, tool_result]
    entries = [
        {"type": "message", "id": "u1", "message": user},
        {"type": "message", "id": "a1", "message": assistant},
        {"type": "message", "id": "t1", "message": tool_result},
    ]
    context = CompactionContext(entries=entries, settings={"reserveTokens": 100, "keepRecentTokens": 0}, chat_assistant=_summary_assistant)

    compacted = compact_conversation(history, context)

    assert history[-1]["role"] == "toolResult"
    assert compacted is not None
    assert compacted[-1]["role"] == "toolResult"
    assert compacted[0]["role"] == "compactionSummary"
    assert context.result is not None
    assert context.result["firstKeptEntryId"] == "u1"


def test_compactor_records_tokenizer_context_count_when_available() -> None:
    history, entries = _compaction_fixture()
    context = CompactionContext(
        entries=entries,
        settings={"reserveTokens": 100, "keepRecentTokens": 0},
        chat_assistant=_summary_assistant,
        token_counter=lambda messages: 4321,
    )

    compacted = compact_conversation(history, context)

    assert compacted is not None
    assert context.result is not None
    assert context.result["tokensBefore"] == 4321


def test_codex_compactor_builds_prefixed_summary_replacement() -> None:
    history, entries = _compaction_fixture()
    settings = {**_compaction_settings(), "keepRecentTokens": 1000}
    context = CompactionContext(entries=entries, settings=settings, chat_assistant=_summary_assistant)

    compacted = codex_compact_conversation(history, context)

    assert compacted is not None
    assert compacted[-1]["role"] == "compactionSummary"
    assert compacted[-1]["summaryFormat"] == "raw"
    assert "Another language model started to solve this problem" in compacted[-1]["summary"]
    assert context.result is not None
    assert context.result["details"]["compactor"] == "codex"


def test_codex_compactor_places_summary_before_retained_tail() -> None:
    history, entries = _compaction_fixture()
    user2 = {"role": "user", "content": [{"type": "text", "text": "continue"}], "timestamp": 4}
    assistant2 = {
        "role": "assistant",
        "content": [{"type": "toolCall", "id": "call_2", "name": "read", "arguments": {"path": "b.txt"}}],
        "usage": {"totalTokens": 7000},
        "stopReason": "toolUse",
        "timestamp": 5,
    }
    tool_result2 = {
        "role": "toolResult",
        "toolCallId": "call_2",
        "toolName": "read",
        "content": [{"type": "text", "text": "more contents"}],
        "timestamp": 6,
    }
    history.extend([user2, assistant2, tool_result2])
    entries.extend(
        [
            {"type": "message", "id": "u2", "message": user2},
            {"type": "message", "id": "a2", "message": assistant2},
            {"type": "message", "id": "t2", "message": tool_result2},
        ]
    )
    settings = {**_compaction_settings(), "keepRecentTokens": 1000}
    context = CompactionContext(entries=entries, settings=settings, chat_assistant=_summary_assistant)

    compacted = codex_compact_conversation(history, context)

    assert compacted is not None
    assert [message["role"] for message in compacted[-4:]] == ["compactionSummary", "user", "assistant", "toolResult"]
    assert compacted[-1]["toolCallId"] == "call_2"


def test_codex_compactor_persisted_entry_replays_live_context() -> None:
    history, entries = _compaction_fixture()
    user2 = {"role": "user", "content": [{"type": "text", "text": "continue"}], "timestamp": 4}
    assistant2 = {
        "role": "assistant",
        "content": [{"type": "toolCall", "id": "call_2", "name": "read", "arguments": {"path": "b.txt"}}],
        "usage": {"totalTokens": 7000},
        "stopReason": "toolUse",
        "timestamp": 5,
    }
    tool_result2 = {
        "role": "toolResult",
        "toolCallId": "call_2",
        "toolName": "read",
        "content": [{"type": "text", "text": "more contents"}],
        "timestamp": 6,
    }
    history.extend([user2, assistant2, tool_result2])
    entries.extend(
        [
            {"type": "message", "id": "u2", "message": user2},
            {"type": "message", "id": "a2", "message": assistant2},
            {"type": "message", "id": "t2", "message": tool_result2},
        ]
    )
    context = CompactionContext(
        entries=entries,
        settings={**_compaction_settings(), "keepRecentTokens": 1000},
        chat_assistant=_summary_assistant,
    )

    compacted = codex_compact_conversation(history, context)
    assert compacted is not None
    assert context.result is not None
    later = {"role": "user", "content": [{"type": "text", "text": "after compaction"}], "timestamp": 7}

    replayed = build_session_context([*entries, _compaction_entry(context.result), {"type": "message", "id": "u3", "message": later}])

    assert replayed == [*compacted, later]


def test_opencode_compactor_builds_anchored_summary() -> None:
    history, entries = _compaction_fixture()
    context = CompactionContext(entries=entries, settings=_compaction_settings(), chat_assistant=_summary_assistant)

    compacted = opencode_compact_conversation(history, context)

    assert compacted is not None
    assert compacted[0]["role"] == "compactionSummary"
    assert compacted[0]["summary"] == "Summary"
    assert compacted[0]["summaryFormat"] == "raw"
    assert context.result is not None
    assert context.result["details"]["compactor"] == "opencode"


def test_opencode_compactor_does_not_replay_dropped_history_when_tail_is_empty() -> None:
    history, entries = _compaction_fixture()
    context = CompactionContext(entries=entries, settings=_compaction_settings(), chat_assistant=_summary_assistant)

    compacted = opencode_compact_conversation(history, context)

    assert compacted is not None
    assert context.result is not None
    assert context.result["firstKeptEntryId"] == ""
    assert build_session_context([*entries, _compaction_entry(context.result)]) == compacted


def test_terminus_2_compactor_builds_question_answer_handoff() -> None:
    history, entries = _compaction_fixture()
    context = CompactionContext(entries=entries, settings=_compaction_settings(), chat_assistant=_summary_assistant)

    compacted = terminus_2_compact_conversation(history, context)

    assert compacted is not None
    assert [message["role"] for message in compacted] == ["user", "user", "assistant", "user"]
    assert "Summary from Previous Agent" in compacted[1]["content"][0]["text"]
    assert "Here are the answers the other agent provided." in compacted[-1]["content"][0]["text"]
    assert context.result is not None
    assert context.result["details"]["compactor"] == "terminus_2"


def test_terminus_2_compactor_persisted_entry_replays_handoff_messages() -> None:
    history, entries = _compaction_fixture()
    context = CompactionContext(entries=entries, settings=_compaction_settings(), chat_assistant=_summary_assistant)

    compacted = terminus_2_compact_conversation(history, context)

    assert compacted is not None
    assert context.result is not None
    assert build_session_context([*entries, _compaction_entry(context.result)]) == compacted


def test_raw_compaction_summary_replays_without_default_wrapper() -> None:
    config = AppConfig.defaults()
    messages = [{"role": "compactionSummary", "summary": "raw summary", "summaryFormat": "raw"}]

    converted = convert_messages_for_openai(messages, "", config)

    assert converted == [{"role": "user", "content": [{"type": "text", "text": "raw summary"}]}]


def test_build_session_context_preserves_raw_compaction_summary_format() -> None:
    entries = [
        {"type": "message", "id": "u1", "message": {"role": "user", "content": [{"type": "text", "text": "kept"}]}},
        {
            "type": "compaction",
            "id": "c1",
            "summary": "raw summary",
            "tokensBefore": 10,
            "firstKeptEntryId": "u1",
            "details": {"summaryFormat": "raw"},
        },
    ]

    context = build_session_context(entries)
    converted = convert_to_llm(context)

    assert context[0]["summaryFormat"] == "raw"
    assert converted[0]["content"][0]["text"] == "raw summary"


def test_max_summary_tokens_respects_explicit_small_output_cap() -> None:
    assert max_summary_tokens({"reserveTokens": 1000, "maxOutputTokens": 128}) == 128
    assert max_summary_tokens({"reserveTokens": 100, "maxOutputTokens": 0}) == 256


def _summary_assistant(messages: list[dict], system_prompt: str, max_tokens: int) -> dict:
    return {
        "role": "assistant",
        "content": [{"type": "text", "text": "Summary"}],
        "stopReason": "stop",
        "timestamp": 1,
    }


def _compaction_fixture() -> tuple[list[dict], list[dict]]:
    user = {"role": "user", "content": [{"type": "text", "text": "inspect"}], "timestamp": 1}
    assistant = {
        "role": "assistant",
        "content": [{"type": "toolCall", "id": "call_1", "name": "read", "arguments": {"path": "a.txt"}}],
        "usage": {"totalTokens": 1000},
        "stopReason": "toolUse",
        "timestamp": 2,
    }
    tool_result = {
        "role": "toolResult",
        "toolCallId": "call_1",
        "toolName": "read",
        "content": [{"type": "text", "text": "contents"}],
        "timestamp": 3,
    }
    history = [user, assistant, tool_result]
    entries = [
        {"type": "message", "id": "u1", "message": user},
        {"type": "message", "id": "a1", "message": assistant},
        {"type": "message", "id": "t1", "message": tool_result},
    ]
    return history, entries


def _compaction_settings() -> dict:
    return {"reserveTokens": 1000, "keepRecentTokens": 0, "contextWindow": 8192, "maxOutputTokens": 2048}


class _CharTokenizer:
    def apply_chat_template(self, messages, tokenize=True, add_generation_prompt=False, tools=None):
        count = 1 if add_generation_prompt else 0
        for message in messages:
            content = message.get("content", "")
            if isinstance(content, str):
                count += len(content)
            elif isinstance(content, list):
                count += sum(len(block.get("text", "")) for block in content if isinstance(block, dict))
        return [0] * count

    def encode(self, text: str, add_special_tokens: bool = False):
        return [0] * len(text)


def _compaction_entry(result: dict) -> dict:
    return {
        "type": "compaction",
        "id": "c1",
        "summary": result["summary"],
        "firstKeptEntryId": result["firstKeptEntryId"],
        "tokensBefore": result["tokensBefore"],
        "details": result["details"],
    }


def _task(tmp_path: Path) -> TaskSpec:
    workspace = tmp_path / "workspace"
    workspace.mkdir(exist_ok=True)
    return TaskSpec(
        task_id="task",
        instance_id="task",
        rollout_index=1,
        category="cat",
        archive_path="archive",
        archive_member_dir="dir",
        source_dir=tmp_path / "source",
        workspace_dir=workspace,
        instruction="do it",
        task_toml={},
        source_files=[],
        workspace_files=[],
        skipped_source_dirs=[],
        prompt="do it",
    )
