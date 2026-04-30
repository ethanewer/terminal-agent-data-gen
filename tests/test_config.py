from pathlib import Path

from terminal_agent_data_gen.config import load_config
from terminal_agent_data_gen.sequence import SequenceLengthValidator


def test_default_config_is_medium_benchmark() -> None:
    config = load_config()

    assert config.dataset.archive_path == "skill_based/medium_shard2.tar.gz"
    assert config.dataset.task_limit == 256
    assert config.dataset.shuffle is True
    assert config.run.concurrency == 128
    assert config.run.verify is True
    assert config.run.agent_preflight is True


def test_smoke_config_is_verified_medium_debug_profile() -> None:
    config = load_config(Path("configs/smoke.toml"))

    assert config.dataset.archive_path == "skill_based/medium_shard2.tar.gz"
    assert config.dataset.task_limit == 8
    assert config.dataset.shuffle is True
    assert config.run.concurrency == 8
    assert config.run.verify is True


def test_load_config_applies_model_specific_defaults(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
    env_file = tmp_path / ".env"
    env_file.write_text("DEEPSEEK_API_KEY=secret\n", encoding="utf-8")
    config_file = tmp_path / "config.toml"
    config_file.write_text(
        f"""
[model]
id = "deepseek-v4-pro"

[run]
env_file = "{env_file}"
""",
        encoding="utf-8",
    )

    config = load_config(config_file)

    assert config.model.id == "deepseek-v4-pro"
    assert config.model.pricing_per_million_tokens["input"] == 0.435
    assert config.api_key() == "secret"


def test_load_config_keeps_custom_pricing(tmp_path: Path) -> None:
    config_file = tmp_path / "config.toml"
    config_file.write_text(
        """
[model]
id = "deepseek-v4-flash"
pricing_per_million_tokens = { input = 9.0, output = 8.0, cache_read = 7.0, cache_write = 6.0 }
""",
        encoding="utf-8",
    )

    config = load_config(config_file)

    assert config.model.pricing_per_million_tokens["input"] == 9.0


def test_load_config_accepts_sequence_tokenizer_settings(tmp_path: Path) -> None:
    config_file = tmp_path / "config.toml"
    config_file.write_text(
        """
[model]
tokenizer_id = "Qwen/Qwen3-8B"
max_sequence_length = 16384
""",
        encoding="utf-8",
    )

    config = load_config(config_file)

    assert config.model.tokenizer_id == "Qwen/Qwen3-8B"
    assert config.model.max_sequence_length == 16384


def test_sequence_validator_requires_tokenizer_when_max_length_is_set(tmp_path: Path) -> None:
    config_file = tmp_path / "config.toml"
    config_file.write_text(
        """
[model]
max_sequence_length = 16384
""",
        encoding="utf-8",
    )
    config = load_config(config_file)

    try:
        SequenceLengthValidator.from_config(config)
    except ValueError as exc:
        assert "tokenizer_id is required" in str(exc)
    else:  # pragma: no cover - assertion clarity
        raise AssertionError("Expected missing tokenizer_id to be rejected")


def test_sequence_validator_uses_context_window_when_tokenizer_is_set() -> None:
    config = load_config()
    config.model.tokenizer_id = "fake-tokenizer"
    config.model.max_sequence_length = None
    config.model.context_window = 12345

    validator = SequenceLengthValidator.from_config(config)

    assert validator is not None
    assert validator.max_sequence_length == 12345
