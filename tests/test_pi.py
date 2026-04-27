from pathlib import Path

from terminal_agent_data_gen.config import AppConfig
from terminal_agent_data_gen.dataset import TaskSpec
from terminal_agent_data_gen.harnesses.pi import PiHarness


def test_pi_command_exposes_harness_customization(tmp_path: Path) -> None:
    config = AppConfig.defaults()
    config.agent.allowed_tools = ["read", "bash"]
    config.agent.system_prompt = "custom system"
    config.agent.append_system_prompt = ["extra"]
    config.agent.extensions = ["ext.ts"]
    config.model.thinking_enabled = False
    task = _task(tmp_path)

    command = PiHarness()._build_command(task, config, tmp_path / "sessions")

    assert "@mariozechner/pi-coding-agent@0.70.2" in command
    assert command[command.index("--model") + 1] == "deepseek-v4-flash"
    assert command[command.index("--thinking") + 1] == "off"
    assert command[command.index("--tools") + 1] == "read,bash"
    assert command[command.index("--system-prompt") + 1] == "custom system"
    assert command[command.index("--append-system-prompt") + 1] == "extra"
    assert command[command.index("--extension") + 1] == "ext.ts"
    assert "--no-context-files" in command


def test_pi_models_json_points_provider_to_recorder(tmp_path: Path) -> None:
    config = AppConfig.defaults()
    pi_dir = tmp_path / "pi"

    PiHarness()._write_models_json(config, "http://127.0.0.1:9999", pi_dir)

    data = (pi_dir / "models.json").read_text(encoding="utf-8")
    assert data.count("http://127.0.0.1:9999") == 1
    assert "TERMINAL_AGENT_RECORDER_API_KEY" in data
    assert '"maxTokens": 384000' in data


def _task(tmp_path: Path) -> TaskSpec:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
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
