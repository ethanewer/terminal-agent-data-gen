from pathlib import Path

from terminal_agent_data_gen.config import load_config


def test_load_config_applies_model_specific_defaults(tmp_path: Path) -> None:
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
