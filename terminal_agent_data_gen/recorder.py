from __future__ import annotations

import copy
import json
import threading
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import httpx
import uvicorn
from starlette.applications import Starlette
from starlette.background import BackgroundTask
from starlette.requests import Request
from starlette.responses import JSONResponse, Response, StreamingResponse
from starlette.routing import Route

from .config import AppConfig
from .sequence import SequenceLengthError, SequenceLengthValidator
from .util import append_jsonl, b64, bytes_sha256, json_sha256, redact_headers, utc_now


HOP_BY_HOP_HEADERS = {
    "connection",
    "keep-alive",
    "proxy-authenticate",
    "proxy-authorization",
    "te",
    "trailer",
    "transfer-encoding",
    "upgrade",
}

DEFAULT_ACTIVE_KEY = "__default__"


class RecorderStore:
    def __init__(
        self,
        run_dir: Path,
        *,
        record_body_base64: bool = True,
        record_request_body_json: bool = True,
        record_api_calls_in_rollouts: bool = True,
        sequence_validator: SequenceLengthValidator | None = None,
    ):
        self.run_dir = run_dir
        self.api_calls_path = run_dir / "api_calls.jsonl"
        self.rollouts_path = run_dir / "rollouts.jsonl"
        self.record_body_base64 = record_body_base64
        self.record_request_body_json = record_request_body_json
        self.record_api_calls_in_rollouts = record_api_calls_in_rollouts
        self.sequence_validator = sequence_validator
        self._lock = threading.Lock()
        self._active_rollouts: dict[str, dict[str, Any]] = {}
        self._call_sequence = 0

    def begin_rollout(
        self,
        rollout_id: str,
        task: dict[str, Any],
        model: dict[str, Any],
        agent: dict[str, Any],
        active_key: str | None = None,
    ) -> None:
        with self._lock:
            key = active_key or DEFAULT_ACTIVE_KEY
            if key in self._active_rollouts:
                raise RuntimeError(f"Rollout already active for key: {key}")
            self._active_rollouts[key] = {
                "schema_version": 1,
                "rollout_id": rollout_id,
                "started_at": utc_now(),
                "task": task,
                "model": model,
                "agent": agent,
                "conversations": [],
                "non_chat_api_calls": [],
                "_last_messages": None,
            }

    def record_call(self, call: dict[str, Any], active_key: str | None = None) -> None:
        with self._lock:
            self._call_sequence += 1
            call = copy.deepcopy(call)
            call["sequence"] = self._call_sequence
            active = self._active_rollouts.get(active_key or DEFAULT_ACTIVE_KEY)
            conversation = None
            if active is not None:
                call["rollout_id"] = active["rollout_id"]
                if _call_has_chat_messages(call):
                    self._validate_chat_call_sequence(call)
                    conversation = self._conversation_for_call(active, call)
                    call["conversation_id"] = conversation["conversation_id"]
                else:
                    call["conversation_id"] = None
            else:
                call["rollout_id"] = None
                call["conversation_id"] = None
            stored_call = self._stored_call(call)
            if active is not None:
                if conversation is not None:
                    conversation["api_calls"].append(
                        stored_call if self.record_api_calls_in_rollouts else self._compact_call(call)
                    )
                elif self.record_api_calls_in_rollouts:
                    active["non_chat_api_calls"].append(stored_call)
                else:
                    active["non_chat_api_calls"].append(self._compact_call(call))
            append_jsonl(self.api_calls_path, stored_call)

    def finish_rollout(
        self,
        run_id: str,
        harness_result: dict[str, Any],
        verification: dict[str, Any] | None = None,
        active_key: str | None = None,
    ) -> dict[str, Any]:
        with self._lock:
            key = active_key or DEFAULT_ACTIVE_KEY
            if key not in self._active_rollouts:
                raise RuntimeError("No active rollout to finish")
            record = self._active_rollouts.pop(key)
            record.pop("_last_messages", None)
            record["run_id"] = run_id
            record["ended_at"] = utc_now()
            record["harness"] = harness_result
            record["verification"] = verification
            append_jsonl(self.rollouts_path, record)
            return copy.deepcopy(record)

    def _conversation_for_call(self, active: dict[str, Any], call: dict[str, Any]) -> dict[str, Any]:
        body = call.get("request", {}).get("body_json")
        messages = body.get("messages") if isinstance(body, dict) and isinstance(body.get("messages"), list) else None
        conversations = active["conversations"]
        if not conversations:
            conversation = self._new_conversation("initial", body, messages, call.get("sequence_length"))
            conversations.append(conversation)
            active["_last_messages"] = copy.deepcopy(messages)
            return conversation

        last_messages = active.get("_last_messages")
        if messages is None or _messages_are_prefix(last_messages, messages):
            conversation = conversations[-1]
        else:
            conversation = self._new_conversation("chat-prefix-change", body, messages, call.get("sequence_length"))
            conversations.append(conversation)
        self._update_conversation_chat_state(conversation, body, messages, call.get("sequence_length"))
        active["_last_messages"] = copy.deepcopy(messages)
        return conversation

    def _new_conversation(
        self,
        reason: str,
        body: Any,
        messages: list[Any] | None,
        sequence_length: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        conversation = {
            "conversation_id": str(uuid.uuid4()),
            "started_at": utc_now(),
            "boundary_reason": reason,
            "prefix_fingerprint": json_sha256(messages or []),
            "messages": [],
            "tools": None,
            "api_calls": [],
        }
        self._update_conversation_chat_state(conversation, body, messages, sequence_length)
        return conversation

    def _update_conversation_chat_state(
        self,
        conversation: dict[str, Any],
        body: Any,
        messages: list[Any] | None,
        sequence_length: dict[str, Any] | None = None,
    ) -> None:
        conversation["messages"] = copy.deepcopy(messages or [])
        if sequence_length is not None:
            conversation["sequence_length"] = copy.deepcopy(sequence_length)
        if isinstance(body, dict):
            tools = body.get("tools")
            if isinstance(tools, list):
                conversation["tools"] = copy.deepcopy(tools)

    def _validate_chat_call_sequence(self, call: dict[str, Any]) -> None:
        if not self.sequence_validator:
            return
        existing = call.get("sequence_length")
        if isinstance(existing, dict):
            if existing.get("compliant", True) and existing.get("stage") == "response":
                return
            self.sequence_validator.validate_call(call["request"]["body_json"], call.get("response", {}).get("body"))
            return
        body = call.get("request", {}).get("body_json")
        if not isinstance(body, dict):
            return
        response = call.get("response", {}).get("body")
        result = self.sequence_validator.validate_call(body, response)
        call["sequence_length"] = result.to_dict()

    def _stored_call(self, call: dict[str, Any]) -> dict[str, Any]:
        stored = copy.deepcopy(call)
        request = stored.get("request")
        if isinstance(request, dict):
            if not self.record_request_body_json:
                request["body_json"] = None
            if not self.record_body_base64:
                request["body_base64"] = None
        response = stored.get("response")
        if isinstance(response, dict) and not self.record_body_base64:
            response["body_base64"] = None
            response.pop("chunks_base64", None)
        return stored

    @staticmethod
    def _compact_call(call: dict[str, Any]) -> dict[str, Any]:
        response = call.get("response") if isinstance(call.get("response"), dict) else {}
        compact = {
            "call_id": call.get("call_id"),
            "sequence": call.get("sequence"),
            "started_at": call.get("started_at"),
            "ended_at": call.get("ended_at"),
            "method": call.get("method"),
            "path": call.get("path"),
            "status_code": response.get("status_code"),
            "stream": response.get("stream"),
        }
        if call.get("sequence_length") is not None:
            compact["sequence_length"] = call.get("sequence_length")
        return compact


def _messages_are_prefix(previous: list[Any] | None, current: list[Any] | None) -> bool:
    if previous is None or current is None:
        return True
    if len(previous) > len(current):
        return False
    return previous == current[: len(previous)]


def _call_has_chat_messages(call: dict[str, Any]) -> bool:
    if call.get("sequence_violation"):
        return False
    body = call.get("request", {}).get("body_json")
    return isinstance(body, dict) and isinstance(body.get("messages"), list)


class RecorderProxy:
    def __init__(self, config: AppConfig, store: RecorderStore, active_key: str | None = None):
        self.config = config
        self.store = store
        self.active_key = active_key
        self.host = config.recorder.host
        self.port = config.recorder.port
        self.base_url = f"http://{self.host}:{self.port}" if self.port else ""
        self.proxy_id = str(uuid.uuid4())
        self._server: uvicorn.Server | None = None
        self._thread: threading.Thread | None = None

    def __enter__(self) -> "RecorderProxy":
        app = create_app(self.config, self.store, active_key=self.active_key, proxy_id=self.proxy_id)
        uvicorn_config = uvicorn.Config(app, host=self.host, port=self.port, log_level="warning", access_log=False)
        self._server = uvicorn.Server(uvicorn_config)
        self._thread = threading.Thread(target=self._server.run, name="recorder-proxy", daemon=True)
        self._thread.start()
        self._wait_until_ready()
        return self

    def __exit__(self, exc_type: object, exc: object, traceback: object) -> None:
        if self._server:
            self._server.should_exit = True
        if self._thread:
            self._thread.join(timeout=10)

    def _wait_until_ready(self) -> None:
        deadline = time.time() + 15
        while time.time() < deadline:
            if not self.port and not self._set_bound_port():
                time.sleep(0.05)
                continue
            try:
                response = httpx.get(f"{self.base_url}/health", timeout=1)
                if response.status_code == 200 and response.json().get("proxy_id") == self.proxy_id:
                    return
            except (httpx.HTTPError, ValueError):
                pass
            time.sleep(0.05)
        raise RuntimeError("Recorder proxy did not start")

    def _set_bound_port(self) -> bool:
        if not self._server:
            return False
        servers = getattr(self._server, "servers", None) or []
        for server in servers:
            sockets = getattr(server, "sockets", None) or []
            if sockets:
                self.port = int(sockets[0].getsockname()[1])
                self.base_url = f"http://{self.host}:{self.port}"
                return True
        return False


def create_app(config: AppConfig, store: RecorderStore, active_key: str | None = None, proxy_id: str | None = None) -> Starlette:
    @asynccontextmanager
    async def lifespan(app: Starlette):
        timeout = httpx.Timeout(config.recorder.forward_timeout_seconds)
        app.state.client = httpx.AsyncClient(timeout=timeout, follow_redirects=False)
        try:
            yield
        finally:
            await app.state.client.aclose()

    async def health(_: Request) -> JSONResponse:
        return JSONResponse({"ok": True, "proxy_id": proxy_id})

    async def models(request: Request) -> JSONResponse:
        body = {
            "object": "list",
            "data": [
                {
                    "id": config.model.id,
                    "object": "model",
                    "owned_by": config.model.provider,
                }
            ],
        }
        store.record_call(_base_call_record(request, b"", None, body, 200, {"content-type": "application/json"}), active_key)
        return JSONResponse(body)

    async def proxy(request: Request) -> Response:
        body_bytes = await request.body()
        body_json = _parse_json(body_bytes)
        request_sequence_length: dict[str, Any] | None = None
        if store.sequence_validator and store.sequence_validator.is_chat_request(body_json):
            if isinstance(body_json, dict) and body_json.get("stream"):
                body = {
                    "error": {
                        "message": "Streaming chat requests are not supported when max_sequence_length validation is enabled.",
                        "type": "sequence_length_streaming_unsupported",
                    }
                }
                call = _base_call_record(
                    request,
                    body_bytes,
                    body_json,
                    body,
                    400,
                    {"content-type": "application/json"},
                    response_body_bytes=json.dumps(body, ensure_ascii=False, separators=(",", ":")).encode("utf-8"),
                )
                call["sequence_violation"] = {"stage": "request", "reason": "streaming_unsupported"}
                store.record_call(call, active_key)
                return JSONResponse(body, status_code=400)
            try:
                request_result = store.sequence_validator.validate_request(body_json)
            except SequenceLengthError as exc:
                call = _sequence_violation_call(request, exc, stage="request", request_body=body_bytes, request_json=body_json)
                store.record_call(call, active_key)
                return JSONResponse(_sequence_violation_response(exc), status_code=413)
            request_sequence_length = request_result.to_dict()
        target_url = _target_url(config.model.base_url, str(request.url.path), str(request.url.query))
        headers = _forward_headers(request, config)
        started_at = utc_now()

        client: httpx.AsyncClient = request.app.state.client
        forward_request = client.build_request(
            request.method,
            target_url,
            content=body_bytes,
            headers=headers,
        )
        try:
            forward_response = await client.send(forward_request, stream=True)
        except Exception as exc:
            call = _base_call_record(request, body_bytes, body_json, {"error": repr(exc)}, 599, {})
            call["started_at"] = started_at
            call["ended_at"] = utc_now()
            call["error"] = repr(exc)
            store.record_call(call, active_key)
            return JSONResponse({"error": {"message": str(exc), "type": "recorder_forward_error"}}, status_code=502)

        response_headers = _response_headers(forward_response.headers)
        is_stream = bool(isinstance(body_json, dict) and body_json.get("stream")) or "text/event-stream" in forward_response.headers.get("content-type", "")
        if is_stream:
            chunks: list[str] = []
            text_preview: list[str] = []

            async def iterator():
                try:
                    async for chunk in forward_response.aiter_bytes():
                        chunks.append(b64(chunk))
                        if config.recorder.record_stream_text_preview:
                            text_preview.append(chunk.decode("utf-8", errors="replace"))
                        yield chunk
                finally:
                    await forward_response.aclose()
                    call = _base_call_record(request, body_bytes, body_json, None, forward_response.status_code, dict(forward_response.headers))
                    call["started_at"] = started_at
                    call["ended_at"] = utc_now()
                    call["response"]["stream"] = True
                    call["response"]["chunks_base64"] = chunks
                    if config.recorder.record_stream_text_preview:
                        call["response"]["chunks_text"] = text_preview
                    store.record_call(call, active_key)

            return StreamingResponse(
                iterator(),
                status_code=forward_response.status_code,
                headers=response_headers,
                background=BackgroundTask(forward_response.aclose),
            )

        try:
            response_body = await forward_response.aread()
        except Exception as exc:
            await forward_response.aclose()
            call = _base_call_record(request, body_bytes, body_json, {"error": repr(exc)}, 599, dict(forward_response.headers))
            call["started_at"] = started_at
            call["ended_at"] = utc_now()
            call["error"] = repr(exc)
            store.record_call(call, active_key)
            return JSONResponse({"error": {"message": str(exc), "type": "recorder_forward_error"}}, status_code=502)
        await forward_response.aclose()
        response_json = _parse_json(response_body)
        response_value: Any = response_json if response_json is not None else {"body_base64": b64(response_body)}
        sequence_length = request_sequence_length
        if store.sequence_validator and store.sequence_validator.is_chat_request(body_json):
            try:
                response_result = store.sequence_validator.validate_call(body_json, response_value)
            except SequenceLengthError as exc:
                call = _sequence_violation_call(request, exc, stage="response", request_body=body_bytes, request_json=body_json)
                call["started_at"] = started_at
                call["ended_at"] = utc_now()
                store.record_call(call, active_key)
                return JSONResponse(_sequence_violation_response(exc), status_code=502)
            sequence_length = response_result.to_dict()
        call = _base_call_record(
            request,
            body_bytes,
            body_json,
            response_value,
            forward_response.status_code,
            dict(forward_response.headers),
            response_body_bytes=response_body,
        )
        call["started_at"] = started_at
        call["ended_at"] = utc_now()
        if sequence_length is not None:
            call["sequence_length"] = sequence_length
        store.record_call(call, active_key)
        return Response(content=response_body, status_code=forward_response.status_code, headers=response_headers)

    routes = [
        Route("/health", health, methods=["GET"]),
        Route("/models", models, methods=["GET"]),
        Route("/v1/models", models, methods=["GET"]),
        Route("/{path:path}", proxy, methods=["GET", "POST", "PUT", "PATCH", "DELETE", "OPTIONS"]),
    ]
    app = Starlette(routes=routes, lifespan=lifespan)
    return app


def _parse_json(body: bytes) -> Any | None:
    if not body:
        return None
    try:
        return json.loads(body.decode("utf-8"))
    except Exception:
        return None


def _base_call_record(
    request: Request,
    request_body: bytes,
    request_json: Any,
    response_body: Any,
    status_code: int,
    response_headers: dict[str, str],
    response_body_bytes: bytes | None = None,
) -> dict[str, Any]:
    return {
        "call_id": str(uuid.uuid4()),
        "started_at": utc_now(),
        "ended_at": utc_now(),
        "method": request.method,
        "path": request.url.path,
        "query": request.url.query,
        "request": {
            "headers": redact_headers(dict(request.headers)),
            "body_sha256": bytes_sha256(request_body),
            "body_json": request_json,
            "body_base64": b64(request_body),
        },
        "response": {
            "status_code": status_code,
            "headers": redact_headers(response_headers),
            "stream": False,
            "body_sha256": bytes_sha256(response_body_bytes) if response_body_bytes is not None else None,
            "body_base64": b64(response_body_bytes) if response_body_bytes is not None else None,
            "body": response_body,
        },
    }


def _sequence_violation_response(error: SequenceLengthError) -> dict[str, Any]:
    return {
        "error": {
            "message": str(error),
            "type": "sequence_length_exceeded",
            "sequence_length": error.result.to_dict(),
        }
    }


def _sequence_violation_call(
    request: Request,
    error: SequenceLengthError,
    *,
    stage: str,
    request_body: bytes = b"",
    request_json: Any | None = None,
) -> dict[str, Any]:
    body = _sequence_violation_response(error)
    status_code = 413 if stage == "request" else 599
    call = _base_call_record(
        request,
        request_body,
        request_json,
        body,
        status_code,
        {"content-type": "application/json"},
        response_body_bytes=json.dumps(body, ensure_ascii=False, separators=(",", ":")).encode("utf-8"),
    )
    call["sequence_length"] = error.result.to_dict()
    call["sequence_violation"] = {"stage": stage, **error.result.to_dict()}
    return call


def _forward_headers(request: Request, config: AppConfig) -> dict[str, str]:
    headers: dict[str, str] = {}
    for key, value in request.headers.items():
        lowered = key.lower()
        if lowered in HOP_BY_HOP_HEADERS or lowered in {"host", "content-length", "authorization"}:
            continue
        headers[key] = value
    api_key = config.api_key()
    if api_key:
        headers["authorization"] = f"Bearer {api_key}"
    return headers


def _response_headers(headers: httpx.Headers) -> dict[str, str]:
    return {
        key: value
        for key, value in headers.items()
        if key.lower() not in HOP_BY_HOP_HEADERS and key.lower() not in {"content-length", "content-encoding"}
    }


def _target_url(base_url: str, incoming_path: str, query: str) -> str:
    base = base_url.rstrip("/")
    parsed = urlsplit(base)
    base_path = parsed.path.rstrip("/")
    path = incoming_path
    if base_path and path.startswith(base_path + "/"):
        path = path[len(base_path) :]
    target = f"{base}{path}"
    if query:
        target += f"?{query}"
    return target
