import base64
import json
import threading
from collections import UserDict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import httpx

from terminal_agent_data_gen.config import AppConfig
from terminal_agent_data_gen.recorder import RecorderProxy
from terminal_agent_data_gen.recorder import RecorderStore
from terminal_agent_data_gen.sequence import SequenceLengthError, SequenceLengthValidator, encoded_length, normalize_messages_for_chat_template


def test_recorder_splits_conversations_on_prefix_change(tmp_path: Path) -> None:
    store = RecorderStore(tmp_path)
    store.begin_rollout("rollout-1", {"task_id": "t"}, {"id": "m"}, {"kind": "local"})

    store.record_call(_call([{"role": "user", "content": "one"}]))
    store.record_call(
        _call(
            [
                {"role": "user", "content": "one"},
                {"role": "assistant", "content": "two"},
            ]
        )
    )
    store.record_call(_call([{"role": "user", "content": "compacted"}]))
    record = store.finish_rollout("run-1", {"status": "success"})

    assert len(record["conversations"]) == 2
    assert record["conversations"][0]["boundary_reason"] == "initial"
    assert record["conversations"][1]["boundary_reason"] == "chat-prefix-change"
    assert len(record["conversations"][0]["api_calls"]) == 2
    assert len(record["conversations"][1]["api_calls"]) == 1
    assert record["conversations"][0]["messages"] == [
        {"role": "user", "content": "one"},
        {"role": "assistant", "content": "two"},
    ]
    assert record["conversations"][0]["tools"] == [{"type": "function", "function": {"name": "read"}}]
    assert record["conversations"][1]["messages"] == [{"role": "user", "content": "compacted"}]


def test_recorder_keeps_non_chat_calls_outside_conversations(tmp_path: Path) -> None:
    store = RecorderStore(tmp_path)
    store.begin_rollout("rollout-1", {"task_id": "t"}, {"id": "m"}, {"kind": "local"})

    store.record_call({"request": {"body_json": None}, "response": {"body": {"object": "list"}}})
    store.record_call(_call([{"role": "user", "content": "one"}]))
    record = store.finish_rollout("run-1", {"status": "success"})

    assert len(record["non_chat_api_calls"]) == 1
    assert len(record["conversations"]) == 1
    assert len(record["conversations"][0]["api_calls"]) == 1


def test_recorder_writes_jsonl(tmp_path: Path) -> None:
    store = RecorderStore(tmp_path)
    store.begin_rollout("rollout-1", {"task_id": "t"}, {"id": "m"}, {"kind": "local"})
    store.record_call(_call([{"role": "user", "content": "one"}]))
    store.finish_rollout("run-1", {"status": "success"})

    api_call = json.loads((tmp_path / "api_calls.jsonl").read_text(encoding="utf-8").splitlines()[0])
    rollout = json.loads((tmp_path / "rollouts.jsonl").read_text(encoding="utf-8").splitlines()[0])
    assert api_call["rollout_id"] == "rollout-1"
    assert rollout["run_id"] == "run-1"


def test_recorder_can_store_compact_api_calls(tmp_path: Path) -> None:
    store = RecorderStore(
        tmp_path,
        record_body_base64=False,
        record_request_body_json=False,
        record_api_calls_in_rollouts=False,
    )
    store.begin_rollout("rollout-1", {"task_id": "t"}, {"id": "m"}, {"kind": "local"})
    call = _call([{"role": "user", "content": "one"}])
    call["request"]["body_base64"] = "large-request"
    call["response"]["body_base64"] = "large-response"
    store.record_call(call)
    rollout = store.finish_rollout("run-1", {"status": "success"})

    api_call = json.loads((tmp_path / "api_calls.jsonl").read_text(encoding="utf-8").splitlines()[0])
    assert api_call["request"]["body_json"] is None
    assert api_call["request"]["body_base64"] is None
    assert api_call["response"]["body_base64"] is None
    assert rollout["conversations"][0]["messages"] == [{"role": "user", "content": "one"}]
    compact = rollout["conversations"][0]["api_calls"][0]
    assert set(compact) == {"call_id", "ended_at", "method", "path", "sequence", "started_at", "status_code", "stream"}
    assert compact["sequence"] == 1


def test_recorder_records_sequence_length_with_custom_tokenizer(tmp_path: Path) -> None:
    store = RecorderStore(tmp_path, sequence_validator=SequenceLengthValidator("fake-tokenizer", 16, tokenizer=_CharTokenizer()))
    store.begin_rollout("rollout-1", {"task_id": "t"}, {"id": "m"}, {"kind": "local"})
    call = _call([{"role": "user", "content": "hi"}])
    call["response"]["body"] = {"choices": [{"message": {"role": "assistant", "content": "ok"}}]}

    store.record_call(call)
    rollout = store.finish_rollout("run-1", {"status": "success"})

    sequence_length = rollout["conversations"][0]["sequence_length"]
    assert sequence_length["tokenizer"] == "fake-tokenizer"
    assert sequence_length["promptTokens"] == 3
    assert sequence_length["completionTokens"] == 2
    assert sequence_length["totalTokens"] == 5
    assert sequence_length["compliant"] is True
    assert sequence_length["method"] == "tokenizer_chat_template"


def test_recorder_rejects_overlength_sequence(tmp_path: Path) -> None:
    store = RecorderStore(tmp_path, sequence_validator=SequenceLengthValidator("fake-tokenizer", 4, tokenizer=_CharTokenizer()))
    store.begin_rollout("rollout-1", {"task_id": "t"}, {"id": "m"}, {"kind": "local"})
    call = _call([{"role": "user", "content": "hi"}])
    call["response"]["body"] = {"choices": [{"message": {"role": "assistant", "content": "ok"}}]}

    try:
        store.record_call(call)
    except SequenceLengthError as exc:
        assert exc.result.total_tokens == 5
    else:  # pragma: no cover - assertion clarity
        raise AssertionError("Expected overlength sequence to be rejected")

    record = store.finish_rollout("run-1", {"status": "error"})
    assert record["conversations"] == []


def test_sequence_length_ignores_provider_usage_counts(tmp_path: Path) -> None:
    store = RecorderStore(tmp_path, sequence_validator=SequenceLengthValidator("fake-tokenizer", 4, tokenizer=_CharTokenizer()))
    store.begin_rollout("rollout-1", {"task_id": "t"}, {"id": "m"}, {"kind": "local"})
    call = _call([{"role": "user", "content": "hi"}])
    call["response"]["body"] = {
        "choices": [{"message": {"role": "assistant", "content": "ok"}}],
        "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
    }

    try:
        store.record_call(call)
    except SequenceLengthError as exc:
        assert exc.result.total_tokens == 5
    else:  # pragma: no cover - assertion clarity
        raise AssertionError("Expected tokenizer-counted sequence to be rejected")


def test_sequence_length_handles_mapping_tokenizer_outputs() -> None:
    assert encoded_length(UserDict({"input_ids": [1, 2, 3]})) == 3


def test_sequence_length_normalizes_openai_text_blocks_for_chat_templates() -> None:
    messages = normalize_messages_for_chat_template(
        [{"role": "user", "content": [{"type": "text", "text": "one"}, {"type": "text", "text": "two"}]}]
    )

    assert messages == [{"role": "user", "content": "one\ntwo"}]


def test_recorder_proxy_rejects_streaming_when_sequence_validation_enabled(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("DEEPSEEK_API_KEY", "real-key")
    config = AppConfig.defaults()
    config.model.base_url = "http://127.0.0.1:9"
    store = RecorderStore(tmp_path, sequence_validator=SequenceLengthValidator("fake-tokenizer", 16, tokenizer=_CharTokenizer()))

    store.begin_rollout("rollout-1", {"task_id": "t"}, config.model_metadata(), config.agent_metadata())
    with RecorderProxy(config, store) as proxy:
        response = httpx.post(
            f"{proxy.base_url}/chat/completions",
            json={"model": "deepseek-v4-flash", "messages": [{"role": "user", "content": "hello"}], "stream": True},
            headers={"authorization": "Bearer dummy"},
        )
    rollout = store.finish_rollout("run-1", {"status": "success"})

    assert response.status_code == 400
    assert response.json()["error"]["type"] == "sequence_length_streaming_unsupported"
    assert rollout["conversations"] == []
    recorded = rollout["non_chat_api_calls"][0]
    assert recorded["sequence_violation"]["reason"] == "streaming_unsupported"
    assert recorded["request"]["body_json"]["messages"][0]["content"] == "hello"
    assert "hello" in base64.b64decode(recorded["request"]["body_base64"]).decode("utf-8")


def test_recorder_proxy_rejects_overlength_request_and_records_request_body(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("DEEPSEEK_API_KEY", "real-key")
    config = AppConfig.defaults()
    config.model.base_url = "http://127.0.0.1:9"
    store = RecorderStore(tmp_path, sequence_validator=SequenceLengthValidator("fake-tokenizer", 4, tokenizer=_CharTokenizer()))

    store.begin_rollout("rollout-1", {"task_id": "t"}, config.model_metadata(), config.agent_metadata())
    with RecorderProxy(config, store) as proxy:
        response = httpx.post(
            f"{proxy.base_url}/chat/completions",
            json={"model": "deepseek-v4-flash", "messages": [{"role": "user", "content": "hello"}]},
            headers={"authorization": "Bearer dummy"},
        )
    rollout = store.finish_rollout("run-1", {"status": "success"})
    api_call = json.loads((tmp_path / "api_calls.jsonl").read_text(encoding="utf-8").splitlines()[0])

    assert response.status_code == 413
    assert response.json()["error"]["type"] == "sequence_length_exceeded"
    assert rollout["conversations"] == []
    assert rollout["non_chat_api_calls"][0]["sequence_violation"]["stage"] == "request"
    assert api_call["request"]["body_json"]["messages"][0]["content"] == "hello"
    assert "hello" in base64.b64decode(api_call["request"]["body_base64"]).decode("utf-8")


def test_recorder_proxy_rejects_overlength_response_without_conversation(tmp_path: Path, monkeypatch) -> None:
    class Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            length = int(self.headers.get("content-length", "0"))
            self.rfile.read(length)
            response = {
                "id": "chatcmpl-test",
                "object": "chat.completion",
                "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}],
            }
            data = json.dumps(response).encode("utf-8")
            self.send_response(200)
            self.send_header("content-type", "application/json")
            self.send_header("content-length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, format: str, *args) -> None:  # noqa: A002
            return

    backend = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=backend.serve_forever, daemon=True)
    thread.start()
    monkeypatch.setenv("DEEPSEEK_API_KEY", "real-key")
    config = AppConfig.defaults()
    config.model.base_url = f"http://127.0.0.1:{backend.server_port}"
    store = RecorderStore(tmp_path, sequence_validator=SequenceLengthValidator("fake-tokenizer", 4, tokenizer=_CharTokenizer()))

    try:
        store.begin_rollout("rollout-1", {"task_id": "t"}, config.model_metadata(), config.agent_metadata())
        with RecorderProxy(config, store) as proxy:
            response = httpx.post(
                f"{proxy.base_url}/chat/completions",
                json={"model": "deepseek-v4-flash", "messages": [{"role": "user", "content": "hi"}]},
                headers={"authorization": "Bearer dummy"},
            )
        rollout = store.finish_rollout("run-1", {"status": "success"})
    finally:
        backend.shutdown()
        thread.join(timeout=5)

    assert response.status_code == 502
    assert response.json()["error"]["type"] == "sequence_length_exceeded"
    assert rollout["conversations"] == []
    recorded = rollout["non_chat_api_calls"][0]
    api_call = json.loads((tmp_path / "api_calls.jsonl").read_text(encoding="utf-8").splitlines()[0])
    assert recorded["sequence_violation"]["stage"] == "response"
    assert recorded["request"]["body_json"]["messages"][0]["content"] == "hi"
    assert "hi" in base64.b64decode(recorded["request"]["body_base64"]).decode("utf-8")
    assert api_call["request"]["body_json"]["messages"][0]["content"] == "hi"
    assert "hi" in base64.b64decode(api_call["request"]["body_base64"]).decode("utf-8")


def test_recorder_proxy_forwards_and_records_chat_body(tmp_path: Path, monkeypatch) -> None:
    seen: dict[str, str] = {}

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            length = int(self.headers.get("content-length", "0"))
            seen["path"] = self.path
            seen["authorization"] = self.headers.get("authorization", "")
            seen["body"] = self.rfile.read(length).decode("utf-8")
            response = {
                "id": "chatcmpl-test",
                "object": "chat.completion",
                "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}],
            }
            data = json.dumps(response).encode("utf-8")
            seen["response_body"] = data.decode("utf-8")
            self.send_response(200)
            self.send_header("content-type", "application/json")
            self.send_header("content-length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, format: str, *args) -> None:  # noqa: A002
            return

    backend = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=backend.serve_forever, daemon=True)
    thread.start()
    monkeypatch.setenv("DEEPSEEK_API_KEY", "real-key")
    config = AppConfig.defaults()
    config.model.base_url = f"http://127.0.0.1:{backend.server_port}"
    store = RecorderStore(tmp_path)

    try:
        store.begin_rollout("rollout-1", {"task_id": "t"}, config.model_metadata(), config.agent_metadata())
        with RecorderProxy(config, store) as proxy:
            request_body = {
                "model": "deepseek-v4-flash",
                "messages": [{"role": "user", "content": "hello"}],
                "tools": [{"type": "function", "function": {"name": "read"}}],
            }
            response = httpx.post(f"{proxy.base_url}/chat/completions", json=request_body, headers={"authorization": "Bearer dummy"})
        rollout = store.finish_rollout("run-1", {"status": "success"})
    finally:
        backend.shutdown()
        thread.join(timeout=5)

    assert response.status_code == 200
    assert seen["path"] == "/chat/completions"
    assert seen["authorization"] == "Bearer real-key"
    assert json.loads(seen["body"]) == request_body
    recorded = rollout["conversations"][0]["api_calls"][0]
    assert rollout["conversations"][0]["messages"] == request_body["messages"]
    assert rollout["conversations"][0]["tools"] == request_body["tools"]
    assert recorded["request"]["headers"]["authorization"] == "<redacted>"
    assert recorded["request"]["body_json"] == request_body
    assert base64.b64decode(recorded["request"]["body_base64"]).decode("utf-8") == seen["body"]
    assert recorded["response"]["body"]["choices"][0]["message"]["content"] == "ok"
    assert base64.b64decode(recorded["response"]["body_base64"]).decode("utf-8") == seen["response_body"]


def test_recorder_proxy_records_response_read_errors(tmp_path: Path, monkeypatch) -> None:
    class Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            length = int(self.headers.get("content-length", "0"))
            self.rfile.read(length)
            self.send_response(200)
            self.send_header("content-type", "application/json")
            self.send_header("content-length", "100")
            self.end_headers()
            self.wfile.write(b'{"partial":')
            self.close_connection = True

        def log_message(self, format: str, *args) -> None:  # noqa: A002
            return

    backend = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=backend.serve_forever, daemon=True)
    thread.start()
    monkeypatch.setenv("DEEPSEEK_API_KEY", "real-key")
    config = AppConfig.defaults()
    config.model.base_url = f"http://127.0.0.1:{backend.server_port}"
    store = RecorderStore(tmp_path)

    try:
        store.begin_rollout("rollout-1", {"task_id": "t"}, config.model_metadata(), config.agent_metadata())
        with RecorderProxy(config, store) as proxy:
            response = httpx.post(
                f"{proxy.base_url}/chat/completions",
                json={"model": "deepseek-v4-flash", "messages": [{"role": "user", "content": "hello"}]},
                headers={"authorization": "Bearer dummy"},
            )
        rollout = store.finish_rollout("run-1", {"status": "success"})
    finally:
        backend.shutdown()
        thread.join(timeout=5)

    assert response.status_code == 502
    recorded = rollout["conversations"][0]["api_calls"][0]
    assert recorded["response"]["status_code"] == 599
    assert recorded["response"]["body"]["error"]
    assert recorded["error"]


def test_recorder_proxy_allocates_distinct_ports_under_parallel_start(tmp_path: Path) -> None:
    config = AppConfig.defaults()
    store = RecorderStore(tmp_path)
    proxies: list[RecorderProxy] = []
    try:
        for index in range(32):
            proxy = RecorderProxy(config, store, active_key=f"rollout-{index}")
            proxy.__enter__()
            proxies.append(proxy)

        ports = [proxy.port for proxy in proxies]
        assert len(set(ports)) == len(ports)
        for proxy in proxies:
            response = httpx.get(f"{proxy.base_url}/health")
            assert response.json()["proxy_id"] == proxy.proxy_id
    finally:
        for proxy in reversed(proxies):
            proxy.__exit__(None, None, None)


def _call(messages: list[dict[str, str]]) -> dict:
    return {
        "request": {
            "body_json": {
                "model": "deepseek-v4-flash",
                "messages": messages,
                "tools": [{"type": "function", "function": {"name": "read"}}],
            }
        },
        "response": {"body": {"choices": []}},
    }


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
