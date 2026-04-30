from __future__ import annotations

import json
import threading
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from .config import AppConfig


TOKEN_COUNT_METHOD = "tokenizer_chat_template"


@dataclass
class SequenceLengthResult:
    tokenizer: str
    max_sequence_length: int
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    compliant: bool
    stage: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "tokenizer": self.tokenizer,
            "maxSequenceLength": self.max_sequence_length,
            "promptTokens": self.prompt_tokens,
            "completionTokens": self.completion_tokens,
            "totalTokens": self.total_tokens,
            "compliant": self.compliant,
            "stage": self.stage,
            "method": TOKEN_COUNT_METHOD,
        }


class SequenceLengthError(ValueError):
    def __init__(self, result: SequenceLengthResult):
        self.result = result
        super().__init__(
            f"{result.stage} sequence length {result.total_tokens} exceeds "
            f"max_sequence_length={result.max_sequence_length} for tokenizer {result.tokenizer}"
        )


class SequenceLengthValidator:
    def __init__(
        self,
        tokenizer_id: str,
        max_sequence_length: int,
        *,
        tokenizer: Any | None = None,
        tokenizer_revision: str | None = None,
        trust_remote_code: bool = False,
    ):
        if max_sequence_length <= 0:
            raise ValueError("max_sequence_length must be positive")
        self.tokenizer_id = tokenizer_id
        self.max_sequence_length = int(max_sequence_length)
        self.tokenizer_revision = tokenizer_revision
        self.trust_remote_code = trust_remote_code
        self._tokenizer = tokenizer
        self._lock = threading.RLock()

    @classmethod
    def from_config(cls, config: AppConfig) -> "SequenceLengthValidator | None":
        max_sequence_length = effective_max_sequence_length(config)
        if max_sequence_length is None or int(max_sequence_length) <= 0:
            return None
        tokenizer_id = config.model.tokenizer_id
        if not tokenizer_id:
            raise ValueError("model.tokenizer_id is required when model.max_sequence_length is set")
        return cls(
            tokenizer_id,
            int(max_sequence_length),
            tokenizer_revision=config.model.tokenizer_revision,
            trust_remote_code=config.model.tokenizer_trust_remote_code,
        )

    @property
    def tokenizer(self) -> Any:
        if self._tokenizer is None:
            try:
                from transformers import AutoTokenizer
            except ModuleNotFoundError as exc:  # pragma: no cover - depends on runtime environment
                raise RuntimeError(
                    "model.max_sequence_length requires Hugging Face tokenization support. "
                    "Install project dependencies with transformers available."
                ) from exc
            kwargs: dict[str, Any] = {"trust_remote_code": self.trust_remote_code}
            if self.tokenizer_revision:
                kwargs["revision"] = self.tokenizer_revision
            self._tokenizer = AutoTokenizer.from_pretrained(self.tokenizer_id, **kwargs)
        return self._tokenizer

    def is_chat_request(self, body: Any) -> bool:
        return isinstance(body, dict) and isinstance(body.get("messages"), list)

    def count_prompt_tokens(self, body: dict[str, Any]) -> int:
        return self.count_messages(body.get("messages") or [], tools=body.get("tools"), add_generation_prompt=True)

    def completion_token_budget(self, body: dict[str, Any], requested_max_tokens: int | None = None) -> int:
        prompt_tokens = self.count_prompt_tokens(body)
        remaining = self.max_sequence_length - prompt_tokens
        if remaining <= 0:
            raise SequenceLengthError(
                SequenceLengthResult(
                    tokenizer=self.tokenizer_id,
                    max_sequence_length=self.max_sequence_length,
                    prompt_tokens=prompt_tokens,
                    completion_tokens=0,
                    total_tokens=prompt_tokens,
                    compliant=False,
                    stage="request",
                )
            )
        if requested_max_tokens is None or requested_max_tokens <= 0:
            return remaining
        return min(int(requested_max_tokens), remaining)

    def validate_request(self, body: dict[str, Any]) -> SequenceLengthResult:
        prompt_tokens = self.count_prompt_tokens(body)
        result = SequenceLengthResult(
            tokenizer=self.tokenizer_id,
            max_sequence_length=self.max_sequence_length,
            prompt_tokens=prompt_tokens,
            completion_tokens=0,
            total_tokens=prompt_tokens,
            compliant=prompt_tokens < self.max_sequence_length,
            stage="request",
        )
        if not result.compliant:
            raise SequenceLengthError(result)
        return result

    def validate_call(self, request_body: dict[str, Any], response_body: Any) -> SequenceLengthResult:
        prompt_tokens = self.count_prompt_tokens(request_body)
        total_tokens = self.count_call_tokens(request_body, response_body, prompt_tokens=prompt_tokens)
        completion_tokens = max(0, total_tokens - prompt_tokens)
        result = SequenceLengthResult(
            tokenizer=self.tokenizer_id,
            max_sequence_length=self.max_sequence_length,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=total_tokens,
            compliant=total_tokens <= self.max_sequence_length,
            stage="response",
        )
        if not result.compliant:
            raise SequenceLengthError(result)
        return result

    def count_call_tokens(self, request_body: dict[str, Any], response_body: Any, *, prompt_tokens: int | None = None) -> int:
        prompt = self.count_prompt_tokens(request_body) if prompt_tokens is None else prompt_tokens
        if not isinstance(response_body, dict):
            return prompt
        choices = response_body.get("choices")
        if not isinstance(choices, list):
            return prompt
        request_messages = request_body.get("messages") or []
        tools = request_body.get("tools")
        totals = []
        for choice in choices:
            if not isinstance(choice, dict):
                continue
            message = choice.get("message")
            if not isinstance(message, dict):
                continue
            content_total = prompt + self.count_text_tokens(self.assistant_completion_text(message))
            full_total = self.count_messages([*request_messages, message], tools=tools, add_generation_prompt=False)
            totals.append(max(content_total, full_total))
        return max(totals) if totals else prompt

    def count_response_completion_tokens(self, response_body: Any) -> int:
        if not isinstance(response_body, dict):
            return 0
        choices = response_body.get("choices")
        if not isinstance(choices, list):
            return 0
        counts = []
        for choice in choices:
            if not isinstance(choice, dict):
                continue
            message = choice.get("message")
            if isinstance(message, dict):
                counts.append(self.count_text_tokens(self.assistant_completion_text(message)))
        return max(counts) if counts else 0

    def assistant_completion_text(self, message: dict[str, Any]) -> str:
        parts: list[str] = []
        reasoning = message.get("reasoning_content") or message.get("reasoning") or message.get("reasoning_text")
        if isinstance(reasoning, str) and reasoning:
            parts.append(reasoning)
        content = message.get("content")
        if isinstance(content, str):
            parts.append(content)
        elif isinstance(content, list):
            parts.extend(block.get("text", "") for block in content if isinstance(block, dict) and block.get("type") == "text")
        tool_calls = message.get("tool_calls")
        if tool_calls:
            parts.append(json.dumps(tool_calls, ensure_ascii=False, separators=(",", ":")))
        return "\n".join(part for part in parts if part)

    def count_messages(self, messages: list[Any], *, tools: Any = None, add_generation_prompt: bool = False) -> int:
        with self._lock:
            tokenizer = self.tokenizer
            if hasattr(tokenizer, "apply_chat_template"):
                kwargs: dict[str, Any] = {
                    "tokenize": True,
                    "add_generation_prompt": add_generation_prompt,
                }
                if tools:
                    kwargs["tools"] = tools
                try:
                    encoded = tokenizer.apply_chat_template(normalize_messages_for_chat_template(messages), **kwargs)
                    return encoded_length(encoded)
                except Exception as exc:
                    if tools:
                        raise RuntimeError(
                            f"Tokenizer {self.tokenizer_id} could not apply its chat template with tools. "
                            "Use a tokenizer/chat template that supports the generated tool-call format."
                        ) from exc
                    raise
            text = json.dumps(
                {"messages": messages, "tools": tools} if tools else {"messages": messages},
                ensure_ascii=False,
                separators=(",", ":"),
            )
            if add_generation_prompt:
                text += "\nassistant:"
            return self.count_text_tokens(text)

    def count_text_tokens(self, text: str) -> int:
        with self._lock:
            encoded = self.tokenizer.encode(text, add_special_tokens=False)
        return encoded_length(encoded)


def encoded_length(encoded: Any) -> int:
    if isinstance(encoded, Mapping) and "input_ids" in encoded:
        return encoded_length(encoded["input_ids"])
    input_ids = getattr(encoded, "input_ids", None)
    if input_ids is not None:
        return encoded_length(input_ids)
    if hasattr(encoded, "tolist"):
        encoded = encoded.tolist()
    if isinstance(encoded, list) and encoded and isinstance(encoded[0], list):
        return len(encoded[0])
    return len(encoded or [])


def normalize_messages_for_chat_template(messages: list[Any]) -> list[Any]:
    normalized: list[Any] = []
    for message in messages:
        if not isinstance(message, dict):
            normalized.append(message)
            continue
        copied = dict(message)
        if "content" in copied:
            copied["content"] = normalize_chat_template_content(copied.get("content"))
        normalized.append(copied)
    return normalized


def normalize_chat_template_content(content: Any) -> Any:
    if isinstance(content, list):
        parts: list[str] = []
        for block in content:
            if not isinstance(block, dict):
                continue
            if isinstance(block.get("text"), str):
                parts.append(block["text"])
            elif block.get("type") in {"image", "image_url"}:
                parts.append("[image]")
        return "\n".join(part for part in parts if part)
    if content is None:
        return ""
    return content


def effective_max_sequence_length(config: AppConfig) -> int | None:
    explicit = config.model.max_sequence_length
    if explicit is not None and int(explicit) > 0:
        return int(explicit)
    if config.model.tokenizer_id and config.model.context_window > 0:
        return int(config.model.context_window)
    return None
