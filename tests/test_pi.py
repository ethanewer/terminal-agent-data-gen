from pathlib import Path

from terminal_agent_data_gen.config import AppConfig
from terminal_agent_data_gen.dataset import TaskSpec
from terminal_agent_data_gen.harnesses.pi import PiHarness, PythonPiAgent, create_all_tools, serialize_conversation


def test_pi_command_uses_local_python_child(tmp_path: Path) -> None:
    command = PiHarness()._build_command(tmp_path / "input.json")

    assert command[1] == "-m"
    assert command[2] == "terminal_agent_data_gen.harnesses.pi"
    assert "--child" in command
    assert "npx" not in command
    assert "@mariozechner/pi-coding-agent" not in command


def test_pi_models_json_points_provider_to_recorder(tmp_path: Path) -> None:
    config = AppConfig.defaults()
    pi_dir = tmp_path / "pi"

    PiHarness()._write_models_json(config, "http://127.0.0.1:9999", pi_dir)

    data = (pi_dir / "models.json").read_text(encoding="utf-8")
    assert data.count("http://127.0.0.1:9999") == 1
    assert "TERMINAL_AGENT_RECORDER_API_KEY" in data
    assert '"maxTokens": 384000' in data
    assert '"thinkingFormat": "deepseek"' in data


def test_pi_rollout_metadata_includes_resolved_agent_surface(tmp_path: Path) -> None:
    config = AppConfig.defaults()
    task = _task(tmp_path)

    metadata = PiHarness().rollout_metadata(task, config, tmp_path / "rollout")

    assert metadata["tool_names_resolved"] == ["read", "bash", "edit", "write"]
    assert [tool["function"]["name"] for tool in metadata["tools_resolved"]] == ["read", "bash", "edit", "write"]
    assert "You are an expert coding assistant operating inside pi" in metadata["system_prompt_resolved"]


def test_pi_chat_payload_matches_default_model_surface(tmp_path: Path) -> None:
    config = AppConfig.defaults()
    config.model.thinking_enabled = True
    config.model.reasoning_effort = "xhigh"
    task = _task(tmp_path)
    agent = PythonPiAgent(task, config, "http://127.0.0.1:9", tmp_path / "pi", tmp_path / "sessions")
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
    assert "You are an expert coding assistant operating inside pi" in payload["messages"][0]["content"]
    assert [tool["function"]["name"] for tool in payload["tools"]] == ["read", "bash", "edit", "write"]
    assert payload["tools"][0]["function"]["description"].startswith("Read the contents of a file.")


def test_pi_allowed_tools_change_prompt_and_tool_list(tmp_path: Path) -> None:
    config = AppConfig.defaults()
    config.agent.allowed_tools = ["read", "grep", "find", "ls"]
    task = _task(tmp_path)
    agent = PythonPiAgent(task, config, "http://127.0.0.1:9", tmp_path / "pi", tmp_path / "sessions")
    try:
        payload = agent._build_chat_payload(
            [{"role": "user", "content": [{"type": "text", "text": "hello"}], "timestamp": 1}],
            agent.system_prompt,
            agent.tools,
        )
    finally:
        agent.close()

    assert [tool["function"]["name"] for tool in payload["tools"]] == ["read", "grep", "find", "ls"]
    system = payload["messages"][0]["content"]
    assert "- grep: Search file contents for patterns (respects .gitignore)" in system
    assert "Prefer grep/find/ls tools over bash" not in system


def test_pi_replays_reasoning_content_for_deepseek_tool_calls(tmp_path: Path) -> None:
    config = AppConfig.defaults()
    task = _task(tmp_path)
    agent = PythonPiAgent(task, config, "http://127.0.0.1:9", tmp_path / "pi", tmp_path / "sessions")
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


def test_pi_tools_execute_with_pi_result_text(tmp_path: Path) -> None:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    tools = create_all_tools(workspace)

    write_result = tools["write"].execute({"path": "a.txt", "content": "one\ntwo\n"})
    assert write_result["content"][0]["text"] == "Successfully wrote 8 bytes to a.txt"

    read_result = tools["read"].execute({"path": "a.txt"})
    assert read_result["content"][0]["text"] == "one\ntwo\n"

    edit_result = tools["edit"].execute({"path": "a.txt", "edits": [{"oldText": "two", "newText": "three"}]})
    assert edit_result["content"][0]["text"] == "Successfully replaced 1 block(s) in a.txt."
    assert (workspace / "a.txt").read_text(encoding="utf-8") == "one\nthree\n"


def test_pi_compaction_serializer_matches_pi_format() -> None:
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
