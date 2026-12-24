"""Deterministic normalization & canonical hashing for OpenAI Chat Completions messages.

Why this exists:
Black-box harnesses (notably Rust `prime-agent`'s `openai_completions/convert.rs`)
re-serialize assistant turns before sending Turn k+1 back over HTTP:
- `serde_json` may sort or re-space `tool_calls[].function.arguments`.
- `content` may toggle between `null`, `""`, or `[{"type": "text", "text": ...}]`
  (sometimes with `cache_control` metadata attached).
- System messages may use `"role": "developer"` when `supportsDeveloperRole` is set.
- Reasoning blocks may arrive under `reasoning_content`, `reasoning`, `reasoning_text`,
  or be stripped depending on the client's `compat` config.

Canonicalizing messages before prefix lookup ensures Turn k+1 reliably hits Turn k's
cached exact token prefix instead of silently falling back to full re-tokenization.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence
from typing import Any

REASONING_FIELD_NAMES: tuple[str, ...] = (
    "reasoning_content",
    "reasoning",
    "reasoning_text",
)


def extract_text_content(content: Any) -> str:
    """Flatten OpenAI message `content` (None, str, or text block list) into a string."""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict):
                btype = block.get("type")
                if btype in ("text", "input_text", "output_text"):
                    parts.append(str(block.get("text", "")))
                else:
                    raise ValueError(
                        f"Unsupported content block type {btype!r}; only text blocks are supported"
                    )
            else:
                raise TypeError(f"Unsupported content block element {type(block).__name__!r}")
        return "".join(parts)
    raise TypeError(f"Unsupported content type {type(content).__name__!r}")


def extract_reasoning_content(msg: dict[str, Any]) -> str:
    """Extract assistant reasoning text from any OpenAI-compatible reasoning field."""
    for field_name in REASONING_FIELD_NAMES:
        val = msg.get(field_name)
        if isinstance(val, str) and val:
            return val
    return ""


def canonicalize_json_arguments(raw_args: Any) -> str:
    """Canonicalize tool-call JSON arguments so key-order / whitespace changes stay invariant."""
    if isinstance(raw_args, dict):
        return json.dumps(raw_args, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    text = str(raw_args) if raw_args is not None else "{}"
    try:
        parsed = json.loads(text)
    except (ValueError, TypeError):
        return text.strip()
    return json.dumps(parsed, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def normalize_openai_tools(raw_tools: Any) -> list[dict[str, Any]]:
    """Validate and normalize OpenAI `tools` declarations (stripping cache_control metadata)."""
    if not raw_tools:
        return []
    if not isinstance(raw_tools, list):
        raise TypeError("'tools' must be a list")
    out: list[dict[str, Any]] = []
    for entry in raw_tools:
        if not isinstance(entry, dict):
            raise TypeError("each entry in 'tools' must be a JSON object")
        if entry.get("type") != "function" or not isinstance(entry.get("function"), dict):
            raise ValueError("each OpenAI tool must be {'type': 'function', 'function': {...}}")
        fn = entry["function"]
        name = fn.get("name")
        if not isinstance(name, str) or not name:
            raise ValueError("each tool function requires a non-empty string 'name'")
        params = fn.get("parameters")
        if params is not None and not isinstance(params, dict):
            raise ValueError(f"tool {name!r} parameters must be a JSON object")
        out.append(
            {
                "type": "function",
                "function": {
                    "name": name,
                    "description": str(fn.get("description") or ""),
                    "parameters": params
                    if params is not None
                    else {"type": "object", "properties": {}},
                },
            }
        )
    return out


def normalize_openai_message(raw: dict[str, Any]) -> dict[str, Any]:
    """Normalize one raw OpenAI chat message into a clean dict for `tml_renderers` & hashing."""
    if not isinstance(raw, dict):
        raise TypeError("each message must be a JSON object")
    role = raw.get("role")
    if role == "developer":
        role = "system"
    if role not in ("system", "user", "assistant", "tool"):
        raise ValueError(
            f"unsupported message role {role!r}: expected system/developer/user/assistant/tool"
        )

    text = extract_text_content(raw.get("content"))

    if role == "system":
        return {"role": "system", "content": text}

    if role == "user":
        return {"role": "user", "content": text}

    if role == "tool":
        call_id = raw.get("tool_call_id")
        if not isinstance(call_id, str) or not call_id:
            raise ValueError("tool messages require a non-empty string 'tool_call_id'")
        msg: dict[str, Any] = {
            "role": "tool",
            "tool_call_id": call_id,
            "content": text,
        }
        name = raw.get("name")
        if isinstance(name, str) and name:
            msg["name"] = name
        return msg

    # role == "assistant"
    msg = {"role": "assistant", "content": text}
    reasoning = extract_reasoning_content(raw)
    if reasoning:
        msg["reasoning_content"] = reasoning

    raw_calls = raw.get("tool_calls")
    if raw_calls:
        if not isinstance(raw_calls, list):
            raise ValueError("'tool_calls' must be a list")
        calls: list[dict[str, Any]] = []
        for idx, entry in enumerate(raw_calls):
            if not isinstance(entry, dict) or not isinstance(entry.get("function"), dict):
                raise TypeError("each tool_call must be an object with a 'function' dict")
            fn = entry["function"]
            fn_name = fn.get("name")
            if not isinstance(fn_name, str) or not fn_name:
                raise ValueError("each tool_call function requires a non-empty string 'name'")
            fn_args = fn.get("arguments")
            args_str = (
                json.dumps(fn_args, ensure_ascii=False)
                if isinstance(fn_args, dict)
                else str(fn_args if fn_args is not None else "{}")
            )
            calls.append(
                {
                    "id": str(entry.get("id") or f"call_{idx}"),
                    "type": "function",
                    "function": {
                        "name": fn_name,
                        "arguments": args_str,
                    },
                }
            )
        msg["tool_calls"] = calls

    return msg


def normalize_openai_messages(raw_messages: Any) -> list[dict[str, Any]]:
    """Normalize a full OpenAI `messages` array, backfilling `tool.name` from earlier tool calls."""
    if not isinstance(raw_messages, list) or not raw_messages:
        raise ValueError("'messages' must be a non-empty list")

    tool_names_by_id: dict[str, str] = {}
    normalized: list[dict[str, Any]] = []
    for raw in raw_messages:
        msg = normalize_openai_message(raw)
        if msg["role"] == "assistant":
            for tc in msg.get("tool_calls") or []:
                tool_names_by_id[tc["id"]] = tc["function"]["name"]
        elif msg["role"] == "tool" and "name" not in msg:
            inferred = tool_names_by_id.get(msg["tool_call_id"])
            if inferred:
                msg["name"] = inferred
        normalized.append(msg)
    return normalized


def canonicalize_tools_key(tools: Sequence[dict[str, Any]]) -> str:
    """Stable SHA-256 hash of normalized tool schemas."""
    if not tools:
        return "no_tools"
    payload = json.dumps(list(tools), sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:24]


def _canonical_message_repr(msg: dict[str, Any], *, include_reasoning: bool) -> dict[str, Any]:
    role = msg["role"]
    if role in ("system", "user"):
        return {"role": role, "content": msg.get("content", "")}
    if role == "tool":
        out_tool: dict[str, Any] = {
            "role": "tool",
            "content": msg.get("content", ""),
        }
        if include_reasoning:
            out_tool["tool_call_id"] = msg.get("tool_call_id", "")
        return out_tool
    # assistant
    out: dict[str, Any] = {
        "role": "assistant",
        "content": (msg.get("content") or "").strip(),
    }
    if include_reasoning:
        out["reasoning"] = (msg.get("reasoning_content") or "").strip()
    tool_calls = msg.get("tool_calls") or []
    if tool_calls:
        out["tool_calls"] = [
            (
                {
                    "id": tc.get("id", ""),
                    "name": tc["function"]["name"],
                    "arguments": canonicalize_json_arguments(tc["function"]["arguments"]),
                }
                if include_reasoning
                else {
                    "name": tc["function"]["name"],
                    "arguments": canonicalize_json_arguments(tc["function"]["arguments"]),
                }
            )
            for tc in tool_calls
        ]
    return out


def compute_prefix_hash(
    tools_key: str,
    normalized_messages: Sequence[dict[str, Any]],
    *,
    include_reasoning: bool = True,
) -> str:
    """Compute a deterministic SHA-256 prefix hash for `(tools_key, messages)`."""
    payload = {
        "tools": tools_key,
        "messages": [
            _canonical_message_repr(m, include_reasoning=include_reasoning)
            for m in normalized_messages
        ],
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()
