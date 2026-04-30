from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any, Literal

from .util import deep_merge, load_dotenv

try:
    import tomllib
except ModuleNotFoundError:  # pragma: no cover - exercised on Python 3.10
    import tomli as tomllib


DEEPSEEK_MODEL_DEFAULTS: dict[str, dict[str, Any]] = {
    "deepseek-v4-flash": {
        "provider": "deepseek",
        "base_url": "https://api.deepseek.com",
        "context_window": 1_000_000,
        "max_tokens": 384_000,
        "pricing_per_million_tokens": {
            "input": 0.14,
            "output": 0.28,
            "cache_read": 0.0028,
            "cache_write": 0.0,
        },
    },
    "deepseek-v4-pro": {
        "provider": "deepseek",
        "base_url": "https://api.deepseek.com",
        "context_window": 1_000_000,
        "max_tokens": 384_000,
        "pricing_per_million_tokens": {
            "input": 0.435,
            "output": 0.87,
            "cache_read": 0.003625,
            "cache_write": 0.0,
        },
    },
}


@dataclass
class DatasetConfig:
    repo_id: str = "nvidia/Nemotron-Terminal-Synthetic-Tasks"
    revision: str = "main"
    archive_path: str = "skill_based/medium_shard2.tar.gz"
    cache_dir: str = ".cache/huggingface"
    task_limit: int = 256
    category: str | None = None
    task_ids: list[str] = field(default_factory=list)
    shuffle: bool = True
    seed: int = 0


@dataclass
class ModelConfig:
    provider: str = "deepseek"
    id: str = "deepseek-v4-flash"
    base_url: str = "https://api.deepseek.com"
    api_key_env: str = "DEEPSEEK_API_KEY"
    thinking_enabled: bool = True
    reasoning_effort: Literal["minimal", "low", "medium", "high", "xhigh", "max"] = "high"
    context_window: int = 1_000_000
    max_tokens: int = 384_000
    tokenizer_id: str | None = None
    tokenizer_revision: str | None = None
    tokenizer_trust_remote_code: bool = False
    max_sequence_length: int | None = None
    pricing_per_million_tokens: dict[str, float] = field(default_factory=dict)


@dataclass
class AgentConfig:
    kind: str = "local"
    path: str = "terminal_agent_data_gen/agent/agents/default.py"
    compactor: str | None = None
    provider: str = "deepseek"
    package: str | None = None
    command: list[str] = field(default_factory=list)
    mode: str = "json"
    allowed_tools: list[str] | None = None
    system_prompt: str | None = None
    tool_names: dict[str, str] = field(default_factory=dict)
    tool_descriptions: dict[str, str] = field(default_factory=dict)
    tool_parameter_descriptions: dict[str, dict[str, str]] = field(default_factory=dict)
    extensions: list[str] = field(default_factory=list)
    prompt_templates: list[str] = field(default_factory=list)
    extra_args: list[str] = field(default_factory=list)
    extension_discovery: bool = True
    prompt_template_discovery: bool = True
    timeout_seconds: int = 1800
    output_capture_max_bytes: int | None = 268_435_456


@dataclass
class RecorderConfig:
    host: str = "127.0.0.1"
    port: int = 0
    output_dir: str = "runs"
    forward_timeout_seconds: int = 3600
    record_stream_text_preview: bool = True
    record_body_base64: bool = True
    record_request_body_json: bool = True
    record_api_calls_in_rollouts: bool = True


@dataclass
class RunConfig:
    env_file: str = "../.env"
    id_prefix: str = "run"
    concurrency: int = 128
    rollouts_per_task: int = 1
    workspace_root: str | None = None
    cleanup_workspaces: bool = False
    prompt_template: str = (
        "Complete the terminal task below in the current workspace.\n\n"
        "Task ID: {task_id}\n\n"
        "{instruction}\n\n"
        "Files from the task environment are already available in the current directory. "
        "Treat the current directory as /app; when the task mentions /app/path, use ./path in this workspace. "
        "Task metadata and tests, when present, are under .task/."
    )
    verify: bool = True
    stop_on_error: bool = False
    agent_preflight: bool = True


@dataclass
class AppConfig:
    dataset: DatasetConfig = field(default_factory=DatasetConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    agent: AgentConfig = field(default_factory=AgentConfig)
    recorder: RecorderConfig = field(default_factory=RecorderConfig)
    run: RunConfig = field(default_factory=RunConfig)

    @classmethod
    def defaults(cls) -> "AppConfig":
        config = cls()
        apply_model_defaults(config.model)
        return config

    @classmethod
    def from_mapping(cls, data: dict[str, Any]) -> "AppConfig":
        config = cls(
            dataset=_dataclass_from_mapping(DatasetConfig, data.get("dataset", {})),
            model=_dataclass_from_mapping(ModelConfig, data.get("model", {})),
            agent=_dataclass_from_mapping(AgentConfig, data.get("agent", {})),
            recorder=_dataclass_from_mapping(RecorderConfig, data.get("recorder", {})),
            run=_dataclass_from_mapping(RunConfig, data.get("run", {})),
        )
        apply_model_defaults(config.model)
        return config

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def model_metadata(self) -> dict[str, Any]:
        effective_max_sequence_length = self.model.max_sequence_length
        if effective_max_sequence_length is None and self.model.tokenizer_id and self.model.context_window > 0:
            effective_max_sequence_length = self.model.context_window
        return {
            **asdict(self.model),
            "api_key_env": self.model.api_key_env,
            "api_key_present": bool(self.api_key()),
            "effective_max_sequence_length": effective_max_sequence_length,
            "token_count_method": "tokenizer_chat_template" if self.model.tokenizer_id and effective_max_sequence_length else None,
        }

    def agent_metadata(self) -> dict[str, Any]:
        return asdict(self.agent)

    def api_key(self) -> str | None:
        import os

        return os.environ.get(self.model.api_key_env)


def apply_model_defaults(model: ModelConfig) -> None:
    defaults = DEEPSEEK_MODEL_DEFAULTS.get(model.id)
    if not defaults:
        return
    known_pricing = [entry["pricing_per_million_tokens"] for entry in DEEPSEEK_MODEL_DEFAULTS.values()]
    for key, value in defaults.items():
        current = getattr(model, key)
        if key == "pricing_per_million_tokens":
            if current in (None, {}, "") or current in known_pricing:
                setattr(model, key, value)
        elif key in {"context_window", "max_tokens"}:
            known_values = [entry[key] for entry in DEEPSEEK_MODEL_DEFAULTS.values()]
            if current in (None, 0) or current in known_values:
                setattr(model, key, value)
        elif current in (None, {}, ""):
            setattr(model, key, value)
    if model.id in DEEPSEEK_MODEL_DEFAULTS:
        model.provider = model.provider or defaults["provider"]
        model.base_url = model.base_url or defaults["base_url"]


def _dataclass_from_mapping(cls: type, data: dict[str, Any]) -> Any:
    valid_fields = {field.name for field in fields(cls)}
    return cls(**{key: value for key, value in data.items() if key in valid_fields})


def load_config(path: str | Path | None = None) -> AppConfig:
    base = AppConfig.defaults().to_dict()
    loaded: dict[str, Any] = {}
    if path:
        config_path = Path(path)
        if not config_path.exists():
            raise FileNotFoundError(config_path)
        if config_path.suffix.lower() == ".json":
            loaded = json.loads(config_path.read_text(encoding="utf-8"))
        else:
            loaded = tomllib.loads(config_path.read_text(encoding="utf-8"))
    config = AppConfig.from_mapping(deep_merge(base, loaded))
    load_dotenv(Path(config.run.env_file))
    return config
