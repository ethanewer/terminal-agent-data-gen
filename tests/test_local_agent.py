from pathlib import Path

import pytest

from terminal_agent_data_gen.config import AppConfig
from terminal_agent_data_gen.dataset import TaskSpec
from terminal_agent_data_gen.agent.agents.bash_only import SYSTEM_PROMPT as BASH_ONLY_SYSTEM_PROMPT
from terminal_agent_data_gen.agent.agents.default import AGENT, SYSTEM_PROMPT, DefaultAgentHarness
from terminal_agent_data_gen.agent.agents.todo import AGENT as TODO_AGENT
from terminal_agent_data_gen.agent.agents.todo import SYSTEM_PROMPT as TODO_SYSTEM_PROMPT
from terminal_agent_data_gen.agent.agent import Agent
from terminal_agent_data_gen.agent.compactors.default import CompactionContext, compact_conversation, serialize_conversation
from terminal_agent_data_gen.agent.runtime import Runtime
from terminal_agent_data_gen.agent.tools import Bash, Read
from terminal_agent_data_gen.runner import _build_harness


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
    config.agent.path = "terminal_agent_data_gen/agent/agents/todo.py"
    task = _task(tmp_path)

    metadata = _build_harness(config).rollout_metadata(task, config, tmp_path / "rollout")

    assert metadata["tool_names_resolved"] == ["read", "bash", "edit", "write", "update_plan"]
    assert metadata["source"]["path"].endswith("terminal_agent_data_gen/agent/agents/todo.py")
    assert metadata["definition"]["source"]["path"].endswith("terminal_agent_data_gen/agent/agents/todo.py")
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


def _summary_assistant(messages: list[dict], system_prompt: str, max_tokens: int) -> dict:
    return {
        "role": "assistant",
        "content": [{"type": "text", "text": "Summary"}],
        "stopReason": "stop",
        "timestamp": 1,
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
