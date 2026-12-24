"""Stateful Conversation-Tree TITO engine backed by `tml_renderers` and Tinker `SamplingClient`.

How it achieves strict TITO (Tokens-In, Tokens-Out) for black-box harnesses like `prime-agent`:

1. Every rollout (`rollout_id`) maintains a prefix tree of completed turns (`TreeNode`s)
   indexed by canonicalized `(tools, messages)` hashes (plus an optional reasoning-agnostic
   secondary key for clients that strip `reasoning_content` from older assistant turns).
2. On Turn k, the engine searches for the longest matching prior `TreeNode` prefix.
   - **Cache hit (normal next turn on Root or any recursive RLM subagent):**
     Only the newly appended `tool` / `user` messages are bridged onto the exact cached raw
     token stream via `renderer.bridge_to_next_turn(...)`. Strict prefix invariance
     (`full_tokens[:len(prev)] == prev`) is asserted at every turn boundary, guaranteeing
     zero retokenization drift, single-`Datum` packing, and full sampler KV-cache reuse.
   - **Fork hit (harness retried/branched from an earlier turn):**
     Opens a new `TITOSegment` copying the ancestor prefix with `loss_mask = 0.0` (so shared
     ancestor tokens are never double-trained) and bridges the new branch cleanly.
   - **Cache miss (Root Turn 0, newly spawned recursive subagent, or context compaction):**
     Renders cleanly via `renderer.render_for_completion(...)`, classifies the branch role
     (`root`, `subagent`, or `compacted`), and opens a fresh `TITOSegment`.
3. Every turn captures exact `prompt_tokens`, `sampled_tokens`, `sampling_logprobs`,
   `loss_mask`, `tagged_spans`, and structured `TurnRecord` telemetry.
"""

from __future__ import annotations

import asyncio
import json
import re
import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

import tinker
from tml_renderers import chat
from tml_renderers.renderer import Renderer

from tinker_tito_proxy.canonical import (
    canonicalize_tools_key,
    compute_prefix_hash,
    normalize_openai_messages,
    normalize_openai_tools,
)
from tinker_tito_proxy.types import (
    BranchRole,
    ParsedAssistantTurn,
    ParsedToolCall,
    RolloutResult,
    RolloutTelemetry,
    SamplingClientLike,
    SpanKind,
    TITOSegment,
    TurnRecord,
)

_CONTEXT_OVERFLOW_PATTERNS = (
    re.compile(r"prompt length plus max_tokens exceeds", re.IGNORECASE),
    re.compile(r"\d+\s*prompt tokens\s*\+\s*\d+\s*max_tokens\s*>\s*\d+", re.IGNORECASE),
    re.compile(r"prompt is too long", re.IGNORECASE),
)

_COMPACTION_MARKERS = (
    "[compaction-summary]",
    "[branch-summary]",
    "<compaction_summary>",
    "context was compacted",
    "compacted summary",
    "previous conversation summary",
    "the conversation history before this point was compacted",
)

_AUXILIARY_SYSTEM_MARKERS = (
    "you are a context summarization assistant",
    "only output the structured summary",
)


class ProxyBadRequestError(ValueError):
    """Client-side 400 error (malformed payload or context-window overflow)."""


def is_context_overflow_error(message: str) -> bool:
    return any(pattern.search(message) for pattern in _CONTEXT_OVERFLOW_PATTERNS)


def _flatten_spans(spans: Sequence[chat.TokenSpan]) -> list[int]:
    out: list[int] = []
    for sp in spans:
        inner = sp.span
        if not isinstance(inner, chat.EncodedTextTokenSpan):
            raise TypeError(f"Expected EncodedTextTokenSpan, got {type(inner).__name__}")
        out.extend(int(t) for t in inner.tokens)
    return out


def parse_assistant_messages(
    parser: Any,
    sampled_tokens: Sequence[int],
    sampled_logprobs: Sequence[float],
    *,
    fallback_tokenizer: Any = None,
) -> ParsedAssistantTurn:
    """Parse raw sampled assistant tokens into reasoning, final text, and tool calls.

    Handles `tml_renderers` parse failures (e.g. max_tokens truncation or malformed tool
    JSON) gracefully without crashing the rollout so exact TITO tokens stay intact.
    """
    tokens_list = [int(t) for t in sampled_tokens]
    logprobs_list = [float(lp) for lp in sampled_logprobs]

    try:
        parsed = parser.parse_tokens(tokens_list)
    except Exception as exc:
        fallback_text = ""
        if fallback_tokenizer is not None:
            try:
                fallback_text = str(
                    fallback_tokenizer.decode(tokens_list, skip_special_tokens=True)
                )
            except Exception:
                fallback_text = ""
        return ParsedAssistantTurn(
            tokens=tuple(tokens_list),
            logprobs=tuple(logprobs_list),
            reasoning_text="",
            content_text=fallback_text,
            tool_calls=(),
            raw_messages=(),
            parse_error=f"{type(exc).__name__}: {exc}",
        )

    raw_msgs = list(parsed.messages)
    openai_dicts = chat.MessageList(raw_msgs).to_openai_chat_dicts()

    reasoning_parts: list[str] = []
    content_parts: list[str] = []
    tool_calls: list[ParsedToolCall] = []

    for msg_dict in openai_dicts:
        rc = msg_dict.get("reasoning_content")
        if isinstance(rc, str) and rc:
            reasoning_parts.append(rc)
        content = msg_dict.get("content")
        if isinstance(content, str) and content:
            content_parts.append(content)
        for idx, tc in enumerate(msg_dict.get("tool_calls") or []):
            fn = tc.get("function") or {}
            tc_id = str(tc.get("id") or f"call_{idx}")
            name = str(fn.get("name") or "")
            raw_args = fn.get("arguments")
            if isinstance(raw_args, dict):
                args_str = json.dumps(raw_args, ensure_ascii=False)
                parsed_args: dict[str, Any] | None = raw_args
                parse_err = None
            else:
                args_str = str(raw_args if raw_args is not None else "{}")
                try:
                    loaded = json.loads(args_str)
                    if isinstance(loaded, dict):
                        parsed_args = loaded
                        parse_err = None
                    else:
                        parsed_args = None
                        parse_err = (
                            f"Tool arguments JSON must be an object, got {type(loaded).__name__}"
                        )
                except json.JSONDecodeError as exc:
                    parsed_args = None
                    parse_err = f"Invalid JSON arguments: {exc}"
            tool_calls.append(
                ParsedToolCall(
                    id=tc_id,
                    name=name,
                    arguments_raw=args_str,
                    arguments=parsed_args,
                    parse_error=parse_err,
                )
            )

    return ParsedAssistantTurn(
        tokens=tuple(tokens_list),
        logprobs=tuple(logprobs_list),
        reasoning_text="\n".join(reasoning_parts),
        content_text="\n".join(content_parts),
        tool_calls=tuple(tool_calls),
        raw_messages=tuple(raw_msgs),
    )


def _classify_delta_kind(delta_messages: Sequence[dict[str, Any]]) -> SpanKind:
    roles = {m["role"] for m in delta_messages}
    if roles == {"tool"}:
        return "tool"
    if "tool" in roles:
        return "tool"
    return "user"


def _looks_like_compaction(normalized_messages: Sequence[dict[str, Any]]) -> bool:
    for msg in normalized_messages:
        if msg["role"] != "user":
            continue
        lower = msg.get("content", "").lower()
        if any(marker in lower for marker in _COMPACTION_MARKERS):
            return True
    return False


def _system_prompt_signature(normalized_messages: Sequence[dict[str, Any]]) -> str:
    return "\n\n".join(m.get("content", "") for m in normalized_messages if m["role"] == "system")


def _is_auxiliary_meta_call(
    normalized_messages: Sequence[dict[str, Any]],
    normalized_tools: Sequence[dict[str, Any]],
) -> bool:
    """Detect internal harness meta-calls (e.g. prime-agent's compaction summarizer)."""
    if normalized_tools:
        return False
    sys_lower = _system_prompt_signature(normalized_messages).lower()
    return any(marker in sys_lower for marker in _AUXILIARY_SYSTEM_MARKERS)


@dataclass
class _TreeNode:
    """Snapshot of the exact token & message state right after an assistant turn."""

    branch_id: str
    segment_len: int
    msg_count: int
    exact_tokens: tuple[int, ...]
    history_messages: tuple[chat.Message, ...]
    tools_key: str
    session_affinity: str | None


@dataclass
class _BranchState:
    """Active mutable state for one contiguous TITO branch (Root, Subagent, or Compacted)."""

    branch_id: str
    segment: TITOSegment
    history_messages: list[chat.Message]
    tools_key: str
    system_sig: str
    turn_index: int = 0
    last_msg_count: int = 0


@dataclass
class _RolloutState:
    """All branches, prefix-tree nodes, and turn records for one `rollout_id`."""

    rollout_id: str
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    scope: dict[str, str | int] = field(default_factory=dict)
    branches: dict[str, _BranchState] = field(default_factory=dict)
    branch_order: list[str] = field(default_factory=list)
    exact_index: dict[str, list[_TreeNode]] = field(default_factory=dict)
    relaxed_index: dict[str, list[_TreeNode]] = field(default_factory=dict)
    turns: list[TurnRecord] = field(default_factory=list)
    next_segment_index: int = 0
    root_session_affinity: str | None = None
    root_system_sig: str | None = None

    def register_node(
        self,
        *,
        exact_hash: str,
        relaxed_hash: str,
        node: _TreeNode,
    ) -> None:
        self.exact_index.setdefault(exact_hash, []).append(node)
        self.relaxed_index.setdefault(relaxed_hash, []).append(node)

    def _pick_best_candidate(
        self,
        candidates: Sequence[_TreeNode],
        *,
        tools_key: str,
        session_affinity: str | None,
    ) -> _TreeNode | None:
        compatible = [n for n in candidates if n.tools_key == tools_key]
        if not compatible:
            return None
        if session_affinity is not None:
            same_session = [n for n in compatible if n.session_affinity == session_affinity]
            if same_session:
                # Prefer the most recent matching node whose segment tail is still at `segment_len`
                for node in reversed(same_session):
                    if self.branches[node.branch_id].segment.total_tokens == node.segment_len:
                        return node
                return same_session[-1]
        # Prefer a live tip node (in-place extension) over a mid-branch node (fork)
        for node in reversed(compatible):
            if self.branches[node.branch_id].segment.total_tokens == node.segment_len:
                return node
        return compatible[-1]

    def find_longest_prefix(
        self,
        *,
        tools_key: str,
        normalized_messages: Sequence[dict[str, Any]],
        session_affinity: str | None,
        allow_relaxed: bool,
    ) -> tuple[_TreeNode, Literal["exact", "relaxed_no_reasoning"]] | None:
        # Check longest non-empty strict prefixes from len-1 down to 1
        for prefix_len in range(len(normalized_messages) - 1, 0, -1):
            prefix_msgs = normalized_messages[:prefix_len]
            exact_h = compute_prefix_hash(tools_key, prefix_msgs, include_reasoning=True)
            candidates = self.exact_index.get(exact_h)
            if candidates:
                best = self._pick_best_candidate(
                    candidates, tools_key=tools_key, session_affinity=session_affinity
                )
                if best is not None:
                    return best, "exact"

            if allow_relaxed:
                relaxed_h = compute_prefix_hash(tools_key, prefix_msgs, include_reasoning=False)
                relaxed_candidates = self.relaxed_index.get(relaxed_h)
                if relaxed_candidates:
                    best = self._pick_best_candidate(
                        relaxed_candidates, tools_key=tools_key, session_affinity=session_affinity
                    )
                    if best is not None:
                        return best, "relaxed_no_reasoning"
        return None


@dataclass(frozen=True)
class CompletionOutcome:
    """Result returned by `TITOProxyEngine.complete_chat` for HTTP serialization."""

    rollout_id: str
    branch_id: str
    turn_index: int
    reasoning_text: str
    content_text: str
    tool_calls: list[dict[str, Any]]
    prompt_tokens: int
    prefix_tokens_reused: int
    completion_tokens: int
    stop_reason: str
    finish_reason: str
    tito_hit: bool
    turn_record: TurnRecord


class TITOProxyEngine:
    """Stateful conversation-tree TITO engine translating OpenAI requests to Tinker sampling."""

    def __init__(
        self,
        *,
        renderer: Renderer,
        sampling_client: SamplingClientLike,
        model_label: str,
        default_max_tokens: int = 4096,
        max_context_tokens: int | None = None,
        allow_relaxed_reasoning_match: bool = True,
    ) -> None:
        self.renderer = renderer
        self._sampling_client = sampling_client
        self.model_label = model_label
        self.default_max_tokens = default_max_tokens
        self.max_context_tokens = max_context_tokens
        self.allow_relaxed_reasoning_match = allow_relaxed_reasoning_match
        self._rollouts: dict[str, _RolloutState] = {}
        self._global_turns: int = 0
        self._global_tito_hits: int = 0
        self._global_tito_continuations: int = 0

    @property
    def sampling_client(self) -> SamplingClientLike:
        return self._sampling_client

    def set_sampling_client(self, sampling_client: SamplingClientLike) -> None:
        """Hot-swap the underlying Tinker `SamplingClient` between RL training steps."""
        self._sampling_client = sampling_client

    def _get_or_create_rollout(self, rollout_id: str) -> _RolloutState:
        state = self._rollouts.get(rollout_id)
        if state is None:
            state = _RolloutState(rollout_id=rollout_id)
            self._rollouts[rollout_id] = state
        return state

    def _build_sampling_params(
        self,
        *,
        max_tokens: int,
        temperature: float | None,
        top_p: float | None,
        top_k: int | None,
        seed: int | None,
        extra_stop: Sequence[str] | None,
    ) -> tinker.SamplingParams:
        renderer_stop = self.renderer.stop()
        if isinstance(renderer_stop, int):
            stop: list[int] | list[str] = [renderer_stop]
        elif isinstance(renderer_stop, str):
            stop = [renderer_stop]
        elif isinstance(renderer_stop, list):
            stop = list(renderer_stop)
        else:
            stop = []

        if extra_stop:
            if stop and isinstance(stop[0], int):
                raise ProxyBadRequestError(
                    "Client 'stop' sequences cannot be combined with this renderer's "
                    "token-ID stop conditions; omit 'stop'."
                )
            stop = [*[str(s) for s in stop], *[str(s) for s in extra_stop]]

        kwargs: dict[str, Any] = {"max_tokens": max_tokens, "stop": stop}
        if temperature is not None:
            kwargs["temperature"] = temperature
        if top_p is not None:
            kwargs["top_p"] = top_p
        if top_k is not None:
            kwargs["top_k"] = top_k
        if seed is not None:
            kwargs["seed"] = seed

        try:
            return tinker.SamplingParams(**kwargs)
        except (ValueError, TypeError) as exc:
            raise ProxyBadRequestError(f"Invalid sampling parameters: {exc}") from exc

    def _classify_new_branch(
        self,
        rollout: _RolloutState,
        *,
        normalized_messages: Sequence[dict[str, Any]],
        normalized_tools: Sequence[dict[str, Any]],
        session_affinity: str | None,
    ) -> tuple[BranchRole, str | None, bool, str]:
        """Classify a cache-miss request as root Turn 0, auxiliary, compaction fold, or subagent."""
        if _is_auxiliary_meta_call(normalized_messages, normalized_tools):
            parent_id = rollout.branch_order[0] if rollout.branch_order else None
            return "auxiliary", parent_id, False, "compaction_summarizer"

        if not rollout.branches:
            return "root", None, False, "initial_root_turn"

        sys_sig = _system_prompt_signature(normalized_messages)
        if _looks_like_compaction(normalized_messages):
            parent_id = rollout.branch_order[0]
            return "compacted", parent_id, True, "compaction_fold"

        if (
            session_affinity is not None
            and rollout.root_session_affinity is not None
            and session_affinity == rollout.root_session_affinity
        ):
            parent_id = rollout.branch_order[0]
            return "compacted", parent_id, True, "root_session_reset_or_compaction"

        if (
            session_affinity is None
            and rollout.root_system_sig is not None
            and sys_sig == rollout.root_system_sig
            and len(normalized_messages) <= rollout.branches[rollout.branch_order[0]].last_msg_count
        ):
            parent_id = rollout.branch_order[0]
            return "compacted", parent_id, True, "root_prefix_reset"

        parent_id = rollout.branch_order[0]
        return "subagent", parent_id, False, "new_subagent_branch"

    async def complete_chat(
        self,
        *,
        rollout_id: str,
        raw_messages: Any,
        raw_tools: Any = None,
        tool_choice: Any = None,
        session_affinity: str | None = None,
        requested_model: str | None = None,
        max_tokens: int | None = None,
        temperature: float | None = None,
        top_p: float | None = None,
        top_k: int | None = None,
        seed: int | None = None,
        extra_stop: Sequence[str] | None = None,
        scope: dict[str, str | int] | None = None,
    ) -> CompletionOutcome:
        """Process one OpenAI Chat Completions turn with stateful conversation-tree TITO."""
        t0 = time.monotonic()

        suppress_tool_calls = tool_choice == "none" or (
            isinstance(tool_choice, dict) and tool_choice.get("type") == "none"
        )
        if tool_choice is not None and not suppress_tool_calls:
            valid_auto = tool_choice == "auto" or (
                isinstance(tool_choice, dict) and tool_choice.get("type") == "auto"
            )
            if not valid_auto:
                raise ProxyBadRequestError(
                    "Forced 'tool_choice' is not supported by tml_renderers; omit it or use auto/none."
                )

        try:
            normalized_tools = [] if suppress_tool_calls else normalize_openai_tools(raw_tools)
            normalized_messages = normalize_openai_messages(raw_messages)
        except (ValueError, TypeError) as exc:
            raise ProxyBadRequestError(str(exc)) from exc

        declared_tool_names = {t["function"]["name"] for t in normalized_tools}
        tools_key = canonicalize_tools_key(normalized_tools)
        effective_max_tokens = max_tokens if max_tokens is not None else self.default_max_tokens
        if effective_max_tokens <= 0:
            raise ProxyBadRequestError("'max_tokens' must be a positive integer")

        sampling_params = self._build_sampling_params(
            max_tokens=effective_max_tokens,
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            seed=seed,
            extra_stop=extra_stop,
        )

        rollout = self._get_or_create_rollout(rollout_id)
        async with rollout.lock:
            if scope:
                rollout.scope.update(scope)

            match = rollout.find_longest_prefix(
                tools_key=tools_key,
                normalized_messages=normalized_messages,
                session_affinity=session_affinity,
                allow_relaxed=self.allow_relaxed_reasoning_match,
            )

            tito_hit = False
            tito_match_mode: Literal["exact", "relaxed_no_reasoning", "miss"] = "miss"
            tito_miss_reason: str | None = None
            prefix_tokens_reused = 0
            delta_prompt_tokens = 0
            parser: Any = None
            prompt_tokens: list[int] = []

            # Plan the state transition without mutating rollout state until sampling succeeds.
            plan_kind: Literal["extend", "fork", "rewrite", "fresh"] = "fresh"
            plan_source_branch_id: str | None = None
            plan_source_seg_len: int = 0
            plan_prev_tokens: list[int] = []
            plan_delta_tokens: list[int] = []
            plan_delta_kind: SpanKind = "prompt"
            plan_base_history: list[chat.Message] = []
            plan_delta_history: list[chat.Message] = []
            plan_fresh_role: BranchRole = "root"
            plan_fresh_parent_id: str | None = None
            plan_fresh_folded: bool = False

            if match is not None:
                matched_node, match_mode = match
                delta_messages = normalized_messages[matched_node.msg_count :]
                prev_tokens = list(matched_node.exact_tokens)
                prefix_spans = [chat.TokenSpan(chat.EncodedTextTokenSpan(prev_tokens))]
                next_msg_list = chat.MessageList.from_openai_chat_dicts(delta_messages)

                full_spans, delta_spans, next_parser = self.renderer.bridge_to_next_turn(
                    prefix_spans,
                    chat.MessageList(list(matched_node.history_messages)),
                    next_msg_list,
                )
                full_tokens = _flatten_spans(full_spans)
                delta_tokens = _flatten_spans(delta_spans)

                prefix_preserved = (
                    full_tokens[: len(prev_tokens)] == prev_tokens
                    and full_tokens[len(prev_tokens) :] == delta_tokens
                )

                if prefix_preserved:
                    tito_hit = True
                    tito_match_mode = match_mode
                    prefix_tokens_reused = len(prev_tokens)
                    delta_prompt_tokens = len(delta_tokens)
                    prompt_tokens = full_tokens
                    parser = next_parser

                    source_branch = rollout.branches[matched_node.branch_id]
                    plan_source_branch_id = matched_node.branch_id
                    plan_source_seg_len = matched_node.segment_len
                    plan_prev_tokens = prev_tokens
                    plan_delta_tokens = delta_tokens
                    plan_delta_kind = _classify_delta_kind(delta_messages)
                    plan_base_history = list(matched_node.history_messages)
                    plan_delta_history = list(next_msg_list.messages)
                    if source_branch.segment.total_tokens == matched_node.segment_len:
                        plan_kind = "extend"
                    else:
                        plan_kind = "fork"
                else:
                    # Renderer rewrote the prefix (e.g., stripped prior thinking).
                    # Never silently corrupt TITO masks: open a clean segment on commit.
                    tito_hit = False
                    tito_match_mode = "miss"
                    tito_miss_reason = "renderer_prefix_rewrite"
                    plan_kind = "rewrite"
                    plan_source_branch_id = matched_node.branch_id
                    plan_base_history = [*matched_node.history_messages, *next_msg_list.messages]
                    prompt_tokens = full_tokens
                    delta_prompt_tokens = len(full_tokens)
                    parser = next_parser
            else:
                role, parent_branch_id, folded, miss_reason = self._classify_new_branch(
                    rollout,
                    normalized_messages=normalized_messages,
                    normalized_tools=normalized_tools,
                    session_affinity=session_affinity,
                )
                tito_miss_reason = miss_reason
                msg_list = chat.MessageList.from_openai_chat_dicts(
                    normalized_messages,
                    tools=normalized_tools or None,
                )
                spans, next_parser = self.renderer.render_for_completion(msg_list)
                prompt_tokens = _flatten_spans(spans)
                delta_prompt_tokens = len(prompt_tokens)
                parser = next_parser
                plan_kind = "fresh"
                plan_base_history = list(msg_list.messages)
                plan_fresh_role = role
                plan_fresh_parent_id = parent_branch_id
                plan_fresh_folded = folded

        # Enforce optional proxy-side context ceiling cleanly before sampling so harnesses
        # like prime-agent trigger mid-task overflow compaction at the training budget.
        if (
            self.max_context_tokens is not None
            and plan_fresh_role != "auxiliary"
            and len(prompt_tokens) > self.max_context_tokens
        ):
            raise ProxyBadRequestError(
                f"prompt is too long: {len(prompt_tokens)} prompt tokens exceeds the context "
                f"window limit ({self.max_context_tokens})"
            )

        # Sample outside the rollout lock so parallel RLM child subagents execute concurrently!
        model_input = tinker.ModelInput.from_ints(prompt_tokens)
        try:
            response = await self._sampling_client.sample(
                prompt=model_input,
                num_samples=1,
                sampling_params=sampling_params,
            )
        except tinker.BadRequestError as exc:
            if is_context_overflow_error(str(exc)):
                raise ProxyBadRequestError(
                    f"prompt is too long: {len(prompt_tokens)} prompt tokens plus "
                    f"{effective_max_tokens} max_tokens exceed the model's context window"
                ) from exc
            raise

        seq = response.sequences[0]
        sampled_tokens = [int(t) for t in seq.tokens]
        raw_logprobs = getattr(seq, "logprobs", None)
        if raw_logprobs is None or len(raw_logprobs) != len(sampled_tokens):
            raise RuntimeError(
                f"SamplingClient returned missing or mismatched logprobs: "
                f"tokens={len(sampled_tokens)}, logprobs={None if raw_logprobs is None else len(raw_logprobs)}"
            )
        sampled_logprobs = [float(lp) for lp in raw_logprobs]
        stop_reason = str(seq.stop_reason or "stop")

        fallback_tok = getattr(self.renderer, "tokenizer", None)
        parsed: ParsedAssistantTurn = parse_assistant_messages(
            parser,
            sampled_tokens,
            sampled_logprobs,
            fallback_tokenizer=fallback_tok,
        )

        emitted_tool_calls = (
            [] if suppress_tool_calls else [tc.to_openai_dict() for tc in parsed.tool_calls]
        )
        unknown_tool_names = [
            tc.name
            for tc in parsed.tool_calls
            if declared_tool_names and tc.name not in declared_tool_names
        ]
        if emitted_tool_calls:
            finish_reason = "tool_calls"
        elif stop_reason == "length":
            finish_reason = "length"
        else:
            finish_reason = "stop"

        emitted_assistant_msg: dict[str, Any] = {
            "role": "assistant",
            "content": parsed.content_text,
        }
        if parsed.reasoning_text:
            emitted_assistant_msg["reasoning_content"] = parsed.reasoning_text
        if emitted_tool_calls:
            emitted_assistant_msg["tool_calls"] = emitted_tool_calls

        wall_ms = round((time.monotonic() - t0) * 1000.0, 2)
        now_utc = time.time()

        async with rollout.lock:
            branch: _BranchState
            if plan_kind == "extend" and plan_source_branch_id is not None:
                source_branch = rollout.branches[plan_source_branch_id]
                if source_branch.segment.total_tokens == plan_source_seg_len:
                    branch = source_branch
                    branch.segment.append_span(
                        plan_delta_tokens,
                        kind=plan_delta_kind,
                        turn_index=branch.turn_index,
                        trainable=False,
                    )
                    branch.history_messages.extend(plan_delta_history)
                else:
                    # Another concurrent call advanced the tip while we sampled: fork cleanly.
                    seg_idx = rollout.next_segment_index
                    rollout.next_segment_index += 1
                    fork_id = f"{source_branch.branch_id}_fork{seg_idx}"
                    fork_seg = TITOSegment(
                        segment_index=seg_idx,
                        branch_id=fork_id,
                        role=source_branch.segment.role,
                        parent_branch_id=source_branch.branch_id,
                        session_affinity=session_affinity or source_branch.segment.session_affinity,
                        folded_from_summary=False,
                    )
                    fork_seg.append_span(
                        plan_prev_tokens, kind="prompt", turn_index=0, trainable=False
                    )
                    fork_seg.append_span(
                        plan_delta_tokens, kind=plan_delta_kind, turn_index=0, trainable=False
                    )
                    branch = _BranchState(
                        branch_id=fork_id,
                        segment=fork_seg,
                        history_messages=[*plan_base_history, *plan_delta_history],
                        tools_key=tools_key,
                        system_sig=source_branch.system_sig,
                        turn_index=0,
                        last_msg_count=len(normalized_messages),
                    )
                    rollout.branches[fork_id] = branch
                    rollout.branch_order.append(fork_id)
            elif plan_kind == "fork" and plan_source_branch_id is not None:
                source_branch = rollout.branches[plan_source_branch_id]
                seg_idx = rollout.next_segment_index
                rollout.next_segment_index += 1
                fork_id = f"{source_branch.branch_id}_fork{seg_idx}"
                fork_seg = TITOSegment(
                    segment_index=seg_idx,
                    branch_id=fork_id,
                    role=source_branch.segment.role,
                    parent_branch_id=source_branch.branch_id,
                    session_affinity=session_affinity or source_branch.segment.session_affinity,
                    folded_from_summary=False,
                )
                fork_seg.append_span(plan_prev_tokens, kind="prompt", turn_index=0, trainable=False)
                fork_seg.append_span(
                    plan_delta_tokens, kind=plan_delta_kind, turn_index=0, trainable=False
                )
                branch = _BranchState(
                    branch_id=fork_id,
                    segment=fork_seg,
                    history_messages=[*plan_base_history, *plan_delta_history],
                    tools_key=tools_key,
                    system_sig=source_branch.system_sig,
                    turn_index=0,
                    last_msg_count=len(normalized_messages),
                )
                rollout.branches[fork_id] = branch
                rollout.branch_order.append(fork_id)
            elif plan_kind == "rewrite" and plan_source_branch_id is not None:
                source_branch = rollout.branches[plan_source_branch_id]
                seg_idx = rollout.next_segment_index
                rollout.next_segment_index += 1
                new_id = f"{source_branch.branch_id}_seg{seg_idx}"
                new_seg = TITOSegment(
                    segment_index=seg_idx,
                    branch_id=new_id,
                    role=source_branch.segment.role,
                    parent_branch_id=source_branch.branch_id,
                    session_affinity=session_affinity or source_branch.segment.session_affinity,
                    folded_from_summary=False,
                )
                new_seg.append_span(prompt_tokens, kind="prompt", turn_index=0, trainable=False)
                branch = _BranchState(
                    branch_id=new_id,
                    segment=new_seg,
                    history_messages=list(plan_base_history),
                    tools_key=tools_key,
                    system_sig=source_branch.system_sig,
                    turn_index=0,
                    last_msg_count=len(normalized_messages),
                )
                rollout.branches[new_id] = branch
                rollout.branch_order.append(new_id)
            else:
                # Fresh branch: re-evaluate role in case root arrived concurrently before us.
                if rollout.branches and plan_fresh_role == "root":
                    role, parent_id, folded, miss_reason = self._classify_new_branch(
                        rollout,
                        normalized_messages=normalized_messages,
                        normalized_tools=normalized_tools,
                        session_affinity=session_affinity,
                    )
                    plan_fresh_role = role
                    plan_fresh_parent_id = parent_id
                    plan_fresh_folded = folded
                    tito_miss_reason = miss_reason

                seg_idx = rollout.next_segment_index
                rollout.next_segment_index += 1
                branch_id = f"{plan_fresh_role}_{seg_idx}"
                sys_sig = _system_prompt_signature(normalized_messages)
                if plan_fresh_role == "root":
                    rollout.root_session_affinity = session_affinity
                    rollout.root_system_sig = sys_sig

                seg = TITOSegment(
                    segment_index=seg_idx,
                    branch_id=branch_id,
                    role=plan_fresh_role,
                    parent_branch_id=plan_fresh_parent_id,
                    session_affinity=session_affinity,
                    folded_from_summary=plan_fresh_folded,
                )
                seg.append_span(
                    prompt_tokens,
                    kind="compaction_summary" if plan_fresh_folded else "prompt",
                    turn_index=0,
                    trainable=False,
                )
                branch = _BranchState(
                    branch_id=branch_id,
                    segment=seg,
                    history_messages=list(plan_base_history),
                    tools_key=tools_key,
                    system_sig=sys_sig,
                    turn_index=0,
                    last_msg_count=len(normalized_messages),
                )
                rollout.branches[branch_id] = branch
                rollout.branch_order.append(branch_id)

            turn_index = branch.turn_index
            branch.segment.append_span(
                sampled_tokens,
                kind="assistant",
                turn_index=turn_index,
                trainable=True,
                logprobs=sampled_logprobs,
            )
            if unknown_tool_names:
                branch.segment.unknown_tool_turn_indices.add(turn_index)

            if parsed.raw_messages:
                branch.history_messages.extend(parsed.raw_messages)
            else:
                stub_text = parsed.content_text[:1000] if parsed.content_text else ""
                stub = chat.MessageList.from_openai_chat_dicts(
                    [{"role": "assistant", "content": stub_text}]
                )
                branch.history_messages.extend(stub.messages)

            branch.turn_index = turn_index + 1
            branch.last_msg_count = len(normalized_messages) + 1

            full_convo_msgs = [*normalized_messages, emitted_assistant_msg]
            exact_h = compute_prefix_hash(tools_key, full_convo_msgs, include_reasoning=True)
            relaxed_h = compute_prefix_hash(tools_key, full_convo_msgs, include_reasoning=False)

            node = _TreeNode(
                branch_id=branch.branch_id,
                segment_len=branch.segment.total_tokens,
                msg_count=len(full_convo_msgs),
                exact_tokens=tuple(branch.segment.tokens),
                history_messages=tuple(branch.history_messages),
                tools_key=tools_key,
                session_affinity=session_affinity or branch.segment.session_affinity,
            )
            rollout.register_node(exact_hash=exact_h, relaxed_hash=relaxed_h, node=node)

            turn_record = TurnRecord(
                rollout_id=rollout_id,
                branch_id=branch.branch_id,
                segment_index=branch.segment.segment_index,
                turn_index=turn_index,
                role=branch.segment.role,
                session_affinity=node.session_affinity,
                tito_hit=tito_hit,
                tito_match_mode=tito_match_mode,
                tito_miss_reason=tito_miss_reason,
                prefix_tokens_reused=prefix_tokens_reused,
                delta_prompt_tokens=delta_prompt_tokens,
                total_prompt_tokens=len(prompt_tokens),
                completion_tokens=len(sampled_tokens),
                stop_reason=stop_reason,
                finish_reason=finish_reason,
                reasoning_text=parsed.reasoning_text,
                content_text=parsed.content_text,
                tool_calls=emitted_tool_calls,
                unknown_tool_names=unknown_tool_names,
                parse_error=parsed.parse_error,
                requested_model=requested_model,
                wall_ms=wall_ms,
                timestamp_utc=now_utc,
            )
            rollout.turns.append(turn_record)

            self._global_turns += 1
            if tito_hit:
                self._global_tito_hits += 1
                self._global_tito_continuations += 1
            elif tito_miss_reason not in (
                "initial_root_turn",
                "new_subagent_branch",
                "compaction_fold",
                "compaction_summarizer",
            ):
                self._global_tito_continuations += 1

        return CompletionOutcome(
            rollout_id=rollout_id,
            branch_id=branch.branch_id,
            turn_index=turn_index,
            reasoning_text=parsed.reasoning_text,
            content_text=parsed.content_text,
            tool_calls=emitted_tool_calls,
            prompt_tokens=len(prompt_tokens),
            prefix_tokens_reused=prefix_tokens_reused,
            completion_tokens=len(sampled_tokens),
            stop_reason=stop_reason,
            finish_reason=finish_reason,
            tito_hit=tito_hit,
            turn_record=turn_record,
        )

    def _compute_telemetry(self, rollout: _RolloutState) -> RolloutTelemetry:
        turns = rollout.turns
        segments = [rollout.branches[bid].segment for bid in rollout.branch_order]
        total_turns = len(turns)
        root_turns = sum(1 for t in turns if t.role == "root")
        subagent_turns = sum(1 for t in turns if t.role == "subagent")
        compacted_turns = sum(1 for t in turns if t.role == "compacted")
        tito_hits = sum(1 for t in turns if t.tito_hit)
        tito_misses = total_turns - tito_hits
        # Continuation turns exclude expected brand-new branch roots (root turn 0, new subagent, compaction)
        expected_fresh = {
            "initial_root_turn",
            "new_subagent_branch",
            "compaction_fold",
            "compaction_summarizer",
        }
        continuation_turns = sum(
            1 for t in turns if t.tito_hit or (t.tito_miss_reason not in expected_fresh)
        )
        hit_rate = (tito_hits / continuation_turns) if continuation_turns > 0 else 1.0
        prefix_reused = sum(t.prefix_tokens_reused for t in turns)
        total_prompt = sum(t.total_prompt_tokens for t in turns)
        total_completion = sum(t.completion_tokens for t in turns)
        kv_ratio = (prefix_reused / total_prompt) if total_prompt > 0 else 0.0
        compaction_folds = sum(1 for s in segments if s.folded_from_summary)
        unknown_tool_turns = sum(1 for t in turns if t.unknown_tool_names)
        parse_errors = sum(1 for t in turns if t.parse_error is not None)

        return RolloutTelemetry(
            rollout_id=rollout.rollout_id,
            total_turns=total_turns,
            root_turns=root_turns,
            subagent_turns=subagent_turns,
            compacted_turns=compacted_turns,
            tito_hits=tito_hits,
            tito_misses=tito_misses,
            tito_continuation_turns=continuation_turns,
            tito_continuation_hit_rate=round(hit_rate, 6),
            prefix_tokens_reused=prefix_reused,
            total_prompt_tokens=total_prompt,
            total_completion_tokens=total_completion,
            effective_kv_reuse_ratio=round(kv_ratio, 6),
            num_segments=len(segments),
            num_trainable_segments=sum(1 for s in segments if s.has_trainable_tokens),
            num_branches=len(rollout.branches),
            compaction_folds=compaction_folds,
            unknown_tool_turns=unknown_tool_turns,
            parse_errors=parse_errors,
        )

    def list_rollouts(self) -> list[str]:
        return list(self._rollouts.keys())

    def get_rollout_telemetry(self, rollout_id: str) -> RolloutTelemetry:
        rollout = self._rollouts.get(rollout_id)
        if rollout is None:
            raise KeyError(f"Unknown rollout_id: {rollout_id!r}")
        return self._compute_telemetry(rollout)

    def peek_rollout(self, rollout_id: str) -> RolloutResult:
        rollout = self._rollouts.get(rollout_id)
        if rollout is None:
            raise KeyError(f"Unknown rollout_id: {rollout_id!r}")
        segments = [rollout.branches[bid].segment for bid in rollout.branch_order]
        return RolloutResult(
            rollout_id=rollout_id,
            segments=segments,
            turns=list(rollout.turns),
            telemetry=self._compute_telemetry(rollout),
            scope=dict(rollout.scope),
        )

    def finalize_rollout(self, rollout_id: str) -> RolloutResult:
        """Pop a finished rollout from memory and return its segments, turns, and telemetry."""
        rollout = self._rollouts.pop(rollout_id, None)
        if rollout is None:
            raise KeyError(f"Unknown rollout_id: {rollout_id!r}")
        segments = [rollout.branches[bid].segment for bid in rollout.branch_order]
        return RolloutResult(
            rollout_id=rollout_id,
            segments=segments,
            turns=list(rollout.turns),
            telemetry=self._compute_telemetry(rollout),
            scope=dict(rollout.scope),
        )

    def discard_rollout(self, rollout_id: str) -> bool:
        """Drop a failed/aborted rollout from memory."""
        return self._rollouts.pop(rollout_id, None) is not None

    def global_stats(self) -> dict[str, Any]:
        hit_rate = (
            self._global_tito_hits / self._global_tito_continuations
            if self._global_tito_continuations > 0
            else 1.0
        )
        return {
            "model": self.model_label,
            "active_rollouts": len(self._rollouts),
            "total_turns": self._global_turns,
            "tito_hits": self._global_tito_hits,
            "tito_continuations": self._global_tito_continuations,
            "tito_continuation_hit_rate": round(hit_rate, 6),
        }
