"""OpenAI-compatible aiohttp HTTP server wrapping `TITOProxyEngine`.

Designed for unmodified black-box harnesses (`prime-agent`, OpenAI SDK, Modal sandboxes):
- Routes `/r/<key>/<value>/.../v1/chat/completions` and `/v1/chat/completions`
- Emits `delta.reasoning_content`, `delta.content`, `delta.tool_calls`, `finish_reason`,
  and `usage.prompt_tokens_details.cached_tokens` (reflecting exact TITO prefix reuse!)
- Exposes `/tito/rollouts/...` control endpoints for external orchestrators, plus an
  in-process `TITOProxyServer` async context manager for direct RL training loops.
"""

from __future__ import annotations

import hmac
import json
import logging
import time
import uuid
from collections.abc import Awaitable, Callable, Sequence
from pathlib import Path
from typing import Any, Self
from urllib.parse import quote, unquote

from aiohttp import web
from tml_renderers.renderer import Renderer

from tinker_tito_proxy.datum import export_rollout_jsonl
from tinker_tito_proxy.tree import ProxyBadRequestError, TITOProxyEngine
from tinker_tito_proxy.types import RolloutResult, SamplingClientLike

logger = logging.getLogger(__name__)

_ENGINE_KEY: web.AppKey[TITOProxyEngine] = web.AppKey("tito_engine", TITOProxyEngine)
_EXPORT_PATH_KEY: web.AppKey[Path | None] = web.AppKey("export_jsonl_path", Path | None)
_SWAP_FN_KEY: web.AppKey[
    Callable[[str | None, str | None], Awaitable[SamplingClientLike]] | None
] = web.AppKey("sampler_swap_fn", object)  # type: ignore[arg-type]

_AUTH_EXEMPT_PATHS = frozenset({"/healthz"})

_SHORT_KEY_ALIASES = {
    "run": "run_id",
    "attempt": "run_attempt",
    "iter": "iteration",
    "group": "group_idx",
    "traj": "traj_idx",
    "rollout": "rollout_id",
}

_INT_SCOPE_KEYS = frozenset({"run_attempt", "iteration", "group_idx", "traj_idx"})

_UNSUPPORTED_OPENAI_KEYS = (
    "functions",
    "function_call",
    "response_format",
    "logit_bias",
    "modalities",
    "audio",
    "prediction",
)


def parse_address(raw_address: str) -> dict[str, str | int]:
    """Parse `/r/<key>/<value>/...` address segments into a typed scope dictionary."""
    stripped = raw_address.strip("/")
    if not stripped:
        return {}
    parts = [unquote(p) for p in stripped.split("/") if p]
    if len(parts) % 2 != 0:
        raise ProxyBadRequestError(
            f"Capture address must contain key/value pairs, got odd segment count: {raw_address!r}"
        )
    scope: dict[str, str | int] = {}
    for idx in range(0, len(parts), 2):
        raw_k, raw_v = parts[idx], parts[idx + 1]
        key = _SHORT_KEY_ALIASES.get(raw_k, raw_k)
        if key in _INT_SCOPE_KEYS:
            try:
                scope[key] = int(raw_v)
            except ValueError as exc:
                raise ProxyBadRequestError(
                    f"Address key {key!r} must be an integer, got {raw_v!r}"
                ) from exc
        else:
            scope[key] = raw_v
    return scope


def format_address(scope: dict[str, str | int]) -> str:
    """Format scope pairs as `/r/<key>/<value>/...` URL prefix."""
    if not scope:
        return ""
    segments: list[str] = ["r"]
    for k, v in scope.items():
        segments.append(quote(str(k), safe=""))
        segments.append(quote(str(v), safe=""))
    return "/" + "/".join(segments)


def _extract_session_affinity(request: web.Request, body: dict[str, Any]) -> str | None:
    for header in ("x-session-affinity", "session_id", "x-client-request-id"):
        val = request.headers.get(header)
        if val:
            return val.strip()
    cache_key = body.get("prompt_cache_key")
    if isinstance(cache_key, str) and cache_key.strip():
        return cache_key.strip()
    return None


def _resolve_rollout_id(request: web.Request, address: dict[str, str | int]) -> str:
    if "rollout_id" in address:
        return str(address["rollout_id"])
    header_id = request.headers.get("x-tito-rollout-id")
    if header_id and header_id.strip():
        return header_id.strip()
    if "run_id" in address and "traj_idx" in address:
        return f"{address['run_id']}_t{address['traj_idx']}"
    return "default"


def _openai_error(
    status: int, message: str, *, err_type: str = "invalid_request_error"
) -> web.Response:
    return web.json_response(
        {"error": {"type": err_type, "message": message, "code": None}},
        status=status,
    )


def _validated_optional_int(
    body: dict[str, Any], key: str, *, positive: bool = False
) -> int | None:
    val = body.get(key)
    if val is None:
        return None
    if isinstance(val, bool) or not isinstance(val, int):
        raise ProxyBadRequestError(f"{key!r} must be an integer")
    if positive and val <= 0:
        raise ProxyBadRequestError(f"{key!r} must be a positive integer")
    return val


def _validated_optional_float(body: dict[str, Any], key: str) -> float | None:
    val = body.get(key)
    if val is None:
        return None
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise ProxyBadRequestError(f"{key!r} must be a number")
    return float(val)


def _validated_stop(value: Any) -> list[str] | None:
    if value is None:
        return None
    if isinstance(value, str):
        return [value]
    if isinstance(value, list) and all(isinstance(x, str) for x in value):
        return list(value)
    raise ProxyBadRequestError("'stop' must be a string or list of strings")


def _sse_data(payload: object) -> bytes:
    body = payload if isinstance(payload, str) else json.dumps(payload, ensure_ascii=False)
    return f"data: {body}\n\n".encode()


async def _serve_sse(request: web.Request, chunks: Sequence[bytes]) -> web.StreamResponse:
    resp = web.StreamResponse(
        headers={
            "Content-Type": "text/event-stream",
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
        }
    )
    try:
        await resp.prepare(request)
        for chunk in chunks:
            await resp.write(chunk)
        await resp.write_eof()
    except ConnectionResetError:
        logger.debug("Client disconnected during SSE response: path=%s", request.path)
    return resp


async def _handle_healthz(request: web.Request) -> web.Response:
    engine = request.app[_ENGINE_KEY]
    return web.json_response({"status": "ok", **engine.global_stats()})


async def _handle_models(request: web.Request) -> web.Response:
    engine = request.app[_ENGINE_KEY]
    return web.json_response(
        {
            "object": "list",
            "data": [
                {
                    "id": engine.model_label,
                    "object": "model",
                    "created": int(time.time()),
                    "owned_by": "tinker-tito-proxy",
                }
            ],
        }
    )


async def _handle_chat_completions(request: web.Request) -> web.StreamResponse:
    engine = request.app[_ENGINE_KEY]
    try:
        address = parse_address(request.match_info.get("address", ""))
        try:
            body = await request.json()
        except (json.JSONDecodeError, UnicodeDecodeError) as exc:
            raise ProxyBadRequestError("Request body must be valid JSON") from exc
        if not isinstance(body, dict):
            raise ProxyBadRequestError("Request body must be a JSON object")

        for unsupported in _UNSUPPORTED_OPENAI_KEYS:
            if body.get(unsupported):
                raise ProxyBadRequestError(f"{unsupported!r} is not supported by tinker-tito-proxy")

        if body.get("n") not in (None, 1):
            raise ProxyBadRequestError("'n' values other than 1 are not supported")

        for pen_key in ("presence_penalty", "frequency_penalty"):
            if body.get(pen_key):
                raise ProxyBadRequestError(f"{pen_key!r} is not supported by tinker-tito-proxy")

        stream_options = body.get("stream_options")
        if stream_options is not None and not isinstance(stream_options, dict):
            raise ProxyBadRequestError("'stream_options' must be an object")
        include_usage = bool(stream_options.get("include_usage")) if stream_options else False

        raw_max = body.get("max_completion_tokens")
        if raw_max is None:
            raw_max = body.get("max_tokens")
            max_tokens = _validated_optional_int(body, "max_tokens", positive=True)
        else:
            max_tokens = _validated_optional_int(body, "max_completion_tokens", positive=True)

        rollout_id = _resolve_rollout_id(request, address)
        session_affinity = _extract_session_affinity(request, body)

        outcome = await engine.complete_chat(
            rollout_id=rollout_id,
            raw_messages=body.get("messages"),
            raw_tools=body.get("tools"),
            tool_choice=body.get("tool_choice"),
            session_affinity=session_affinity,
            requested_model=str(body["model"]) if body.get("model") is not None else None,
            max_tokens=max_tokens,
            temperature=_validated_optional_float(body, "temperature"),
            top_p=_validated_optional_float(body, "top_p"),
            top_k=_validated_optional_int(body, "top_k", positive=True),
            seed=_validated_optional_int(body, "seed"),
            extra_stop=_validated_stop(body.get("stop")),
            scope=address,
        )
    except ProxyBadRequestError as exc:
        logger.warning("Rejected request path=%s: %s", request.path, exc)
        return _openai_error(400, str(exc))

    completion_id = f"chatcmpl-{uuid.uuid4().hex}"
    created = int(time.time())
    usage: dict[str, Any] = {
        "prompt_tokens": outcome.prompt_tokens,
        "completion_tokens": outcome.completion_tokens,
        "total_tokens": outcome.prompt_tokens + outcome.completion_tokens,
        "prompt_tokens_details": {
            "cached_tokens": outcome.prefix_tokens_reused,
        },
    }

    if not body.get("stream"):
        msg_payload: dict[str, Any] = {
            "role": "assistant",
            "content": outcome.content_text
            if outcome.content_text or not outcome.tool_calls
            else None,
        }
        if outcome.reasoning_text:
            msg_payload["reasoning_content"] = outcome.reasoning_text
        if outcome.tool_calls:
            msg_payload["tool_calls"] = outcome.tool_calls
        return web.json_response(
            {
                "id": completion_id,
                "object": "chat.completion",
                "created": created,
                "model": engine.model_label,
                "choices": [
                    {
                        "index": 0,
                        "message": msg_payload,
                        "finish_reason": outcome.finish_reason,
                    }
                ],
                "usage": usage,
            }
        )

    chunk_base = {
        "id": completion_id,
        "object": "chat.completion.chunk",
        "created": created,
        "model": engine.model_label,
    }
    stream_choices: list[dict[str, Any]] = [
        {"index": 0, "delta": {"role": "assistant"}, "finish_reason": None},
    ]
    if outcome.reasoning_text:
        stream_choices.append(
            {
                "index": 0,
                "delta": {"reasoning_content": outcome.reasoning_text},
                "finish_reason": None,
            }
        )
    if outcome.content_text or (not outcome.tool_calls and not outcome.reasoning_text):
        stream_choices.append(
            {
                "index": 0,
                "delta": {"content": outcome.content_text},
                "finish_reason": None,
            }
        )
    if outcome.tool_calls:
        stream_choices.append(
            {
                "index": 0,
                "delta": {
                    "tool_calls": [
                        {"index": idx, **tc} for idx, tc in enumerate(outcome.tool_calls)
                    ]
                },
                "finish_reason": None,
            }
        )
    stream_choices.append({"index": 0, "delta": {}, "finish_reason": outcome.finish_reason})

    chunks: list[bytes] = []
    for choice in stream_choices:
        payload: dict[str, Any] = {**chunk_base, "choices": [choice]}
        if include_usage:
            payload["usage"] = None
        chunks.append(_sse_data(payload))
    if include_usage:
        chunks.append(_sse_data({**chunk_base, "choices": [], "usage": usage}))
    chunks.append(_sse_data("[DONE]"))
    return await _serve_sse(request, chunks)


async def _handle_list_rollouts(request: web.Request) -> web.Response:
    engine = request.app[_ENGINE_KEY]
    rollouts = [engine.get_rollout_telemetry(rid).to_dict() for rid in engine.list_rollouts()]
    return web.json_response({"rollouts": rollouts})


async def _handle_rollout_summary(request: web.Request) -> web.Response:
    engine = request.app[_ENGINE_KEY]
    rid = unquote(request.match_info["rollout_id"])
    try:
        telem = engine.get_rollout_telemetry(rid)
    except KeyError:
        return _openai_error(404, f"Unknown rollout_id: {rid!r}", err_type="not_found_error")
    return web.json_response(telem.to_dict())


async def _handle_rollout_finalize(request: web.Request) -> web.Response:
    engine = request.app[_ENGINE_KEY]
    rid = unquote(request.match_info["rollout_id"])
    try:
        result = engine.finalize_rollout(rid)
    except KeyError:
        return _openai_error(404, f"Unknown rollout_id: {rid!r}", err_type="not_found_error")
    export_path = request.app[_EXPORT_PATH_KEY]
    if export_path is not None:
        export_rollout_jsonl(result, export_path, append=True)
    return web.json_response(result.to_dict())


async def _handle_rollout_delete(request: web.Request) -> web.Response:
    engine = request.app[_ENGINE_KEY]
    rid = unquote(request.match_info["rollout_id"])
    deleted = engine.discard_rollout(rid)
    if not deleted:
        return _openai_error(404, f"Unknown rollout_id: {rid!r}", err_type="not_found_error")
    return web.json_response({"deleted": True, "rollout_id": rid})


async def _handle_set_model_path(request: web.Request) -> web.Response:
    swap_fn = request.app[_SWAP_FN_KEY]
    if swap_fn is None:
        return _openai_error(
            400,
            "Remote sampler hot-swap is not configured on this server.",
            err_type="invalid_request_error",
        )
    try:
        body = await request.json()
    except (json.JSONDecodeError, UnicodeDecodeError):
        return _openai_error(400, "Request body must be valid JSON")
    if not isinstance(body, dict):
        return _openai_error(400, "Request body must be a JSON object")
    model_path = body.get("model_path")
    base_model = body.get("base_model")
    if model_path is not None and not isinstance(model_path, str):
        return _openai_error(400, "'model_path' must be a string or null")
    if base_model is not None and not isinstance(base_model, str):
        return _openai_error(400, "'base_model' must be a string or null")
    new_client = await swap_fn(model_path, base_model)
    engine = request.app[_ENGINE_KEY]
    engine.set_sampling_client(new_client)
    return web.json_response(
        {
            "ok": True,
            "model_path": model_path,
            "base_model": base_model,
            "model": engine.model_label,
        }
    )


def _make_auth_middleware(auth_token: str) -> Any:
    @web.middleware
    async def middleware(
        request: web.Request, handler: Callable[[web.Request], Awaitable[web.StreamResponse]]
    ) -> web.StreamResponse:
        if request.path in _AUTH_EXEMPT_PATHS:
            return await handler(request)
        presented = request.headers.get("x-api-key")
        if presented is None:
            auth = request.headers.get("Authorization", "")
            if auth.startswith("Bearer "):
                presented = auth.removeprefix("Bearer ")
        if presented is None or not hmac.compare_digest(presented, auth_token):
            return _openai_error(
                401, "Invalid proxy authentication token", err_type="authentication_error"
            )
        return await handler(request)

    return middleware


def make_app(
    engine: TITOProxyEngine,
    *,
    auth_token: str | None = None,
    export_jsonl_path: str | Path | None = None,
    sampler_swap_fn: Callable[[str | None, str | None], Awaitable[SamplingClientLike]]
    | None = None,
) -> web.Application:
    """Create the aiohttp `web.Application` for `TITOProxyEngine`."""
    middlewares = [_make_auth_middleware(auth_token)] if auth_token else []
    app = web.Application(middlewares=middlewares, client_max_size=32 * 1024 * 1024)
    app[_ENGINE_KEY] = engine
    app[_EXPORT_PATH_KEY] = Path(export_jsonl_path) if export_jsonl_path else None
    app[_SWAP_FN_KEY] = sampler_swap_fn

    app.router.add_get("/healthz", _handle_healthz)
    app.router.add_get("/v1/models", _handle_models)
    app.router.add_get("/r/{address:.+}/v1/models", _handle_models)
    app.router.add_post("/v1/chat/completions", _handle_chat_completions)
    app.router.add_post("/r/{address:.+}/v1/chat/completions", _handle_chat_completions)

    app.router.add_get("/tito/rollouts", _handle_list_rollouts)
    app.router.add_get("/tito/rollouts/{rollout_id}/summary", _handle_rollout_summary)
    app.router.add_post("/tito/rollouts/{rollout_id}/finalize", _handle_rollout_finalize)
    app.router.add_delete("/tito/rollouts/{rollout_id}", _handle_rollout_delete)
    app.router.add_post("/tito/model_path", _handle_set_model_path)
    return app


class TITOProxyServer:
    """In-process async HTTP server wrapping `TITOProxyEngine` for RL/SFT training loops."""

    def __init__(
        self,
        *,
        renderer: Renderer,
        sampling_client: SamplingClientLike,
        model_label: str,
        host: str = "127.0.0.1",
        port: int = 0,
        auth_token: str | None = None,
        default_max_tokens: int = 4096,
        max_context_tokens: int | None = None,
        allow_relaxed_reasoning_match: bool = True,
        export_jsonl_path: str | Path | None = None,
        sampler_swap_fn: Callable[[str | None, str | None], Awaitable[SamplingClientLike]]
        | None = None,
    ) -> None:
        self.engine = TITOProxyEngine(
            renderer=renderer,
            sampling_client=sampling_client,
            model_label=model_label,
            default_max_tokens=default_max_tokens,
            max_context_tokens=max_context_tokens,
            allow_relaxed_reasoning_match=allow_relaxed_reasoning_match,
        )
        self._host = host
        self._requested_port = port
        self._auth_token = auth_token
        self._export_jsonl_path = Path(export_jsonl_path) if export_jsonl_path else None
        self._sampler_swap_fn = sampler_swap_fn
        self._runner: web.AppRunner | None = None
        self._bound_port: int | None = None

    @property
    def port(self) -> int:
        if self._bound_port is None:
            raise RuntimeError("TITOProxyServer has not been started")
        return self._bound_port

    @property
    def base_url(self) -> str:
        return f"http://{self._host}:{self.port}/v1"

    def rollout_base_url(
        self,
        rollout_id: str,
        *,
        public_origin: str | None = None,
        **extra_scope: str | int,
    ) -> str:
        """Build a rollout-scoped OpenAI `base_url` (e.g. for `prime-agent` `models.json`)."""
        origin = (public_origin or f"http://{self._host}:{self.port}").rstrip("/")
        scope: dict[str, str | int] = {"rollout_id": rollout_id, **extra_scope}
        return f"{origin}{format_address(scope)}/v1"

    def build_prime_models_json(
        self,
        rollout_id: str,
        *,
        provider_name: str = "tinker-tito",
        api_key: str = "tinker-tito-local",
        context_window: int = 131072,
        max_tokens: int = 16384,
        public_origin: str | None = None,
        **extra_scope: str | int,
    ) -> str:
        """Generate a ready-to-use `prime-agent` `models.json` pointed at this rollout."""
        payload = {
            "providers": {
                provider_name: {
                    "api": "openai-completions",
                    "baseUrl": self.rollout_base_url(
                        rollout_id, public_origin=public_origin, **extra_scope
                    ),
                    "apiKey": self._auth_token or api_key,
                    "models": [
                        {
                            "id": self.engine.model_label,
                            "name": self.engine.model_label,
                            "api": "openai-completions",
                            "reasoning": True,
                            "contextWindow": context_window,
                            "maxTokens": max_tokens,
                            "compat": {
                                "supportsStore": False,
                                "supportsDeveloperRole": False,
                                "supportsReasoningEffort": False,
                                "maxTokensField": "max_tokens",
                                "supportsUsageInStreaming": True,
                                "sendSessionAffinityHeaders": True,
                                "requiresReasoningContentOnAssistantMessages": True,
                            },
                        }
                    ],
                }
            }
        }
        return json.dumps(payload, indent=2)

    def set_sampling_client(self, sampling_client: SamplingClientLike) -> None:
        self.engine.set_sampling_client(sampling_client)

    def finalize_rollout(self, rollout_id: str) -> RolloutResult:
        result = self.engine.finalize_rollout(rollout_id)
        if self._export_jsonl_path is not None:
            export_rollout_jsonl(result, self._export_jsonl_path, append=True)
        return result

    def discard_rollout(self, rollout_id: str) -> bool:
        return self.engine.discard_rollout(rollout_id)

    async def start(self) -> None:
        app = make_app(
            self.engine,
            auth_token=self._auth_token,
            export_jsonl_path=self._export_jsonl_path,
            sampler_swap_fn=self._sampler_swap_fn,
        )
        self._runner = web.AppRunner(app)
        await self._runner.setup()
        site = web.TCPSite(self._runner, self._host, self._requested_port)
        await site.start()
        self._bound_port = int(self._runner.addresses[0][1])

    async def close(self) -> None:
        runner, self._runner = self._runner, None
        self._bound_port = None
        if runner is not None:
            await runner.cleanup()

    async def __aenter__(self) -> Self:
        await self.start()
        return self

    async def __aexit__(self, *_: object) -> None:
        await self.close()
