"""Core data types and sampling protocols for `tinker-tito-proxy`."""

from __future__ import annotations

from collections.abc import Awaitable, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal, Protocol, runtime_checkable

import tinker

SpanKind = Literal[
    "prompt",
    "assistant",
    "tool",
    "user",
    "compaction_summary",
]

BranchRole = Literal[
    "root",
    "subagent",
    "compacted",
    "auxiliary",
]


@runtime_checkable
class SampledSequenceLike(Protocol):
    """Minimal slice of `tinker.types.SampledSequence` required by the proxy."""

    @property
    def tokens(self) -> Sequence[int]: ...

    @property
    def logprobs(self) -> Sequence[float] | None: ...

    @property
    def stop_reason(self) -> str | None: ...


@runtime_checkable
class SampleResponseLike(Protocol):
    """Minimal slice of `tinker.types.SampleResponse` required by the proxy."""

    @property
    def sequences(self) -> Sequence[SampledSequenceLike]: ...


@runtime_checkable
class SamplingClientLike(Protocol):
    """Minimal slice of `tinker.SamplingClient` (or async mock) required by the proxy."""

    def sample(
        self,
        prompt: tinker.ModelInput,
        num_samples: int,
        sampling_params: tinker.SamplingParams,
    ) -> Awaitable[SampleResponseLike]: ...


@dataclass(frozen=True)
class TaggedTokenSpan:
    """Auditable token span annotation inside a `TITOSegment`."""

    kind: SpanKind
    start: int
    end: int
    turn_index: int
    trainable: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "start": self.start,
            "end": self.end,
            "turn_index": self.turn_index,
            "trainable": self.trainable,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> TaggedTokenSpan:
        return cls(
            kind=data["kind"],
            start=int(data["start"]),
            end=int(data["end"]),
            turn_index=int(data["turn_index"]),
            trainable=bool(data["trainable"]),
        )


@dataclass(frozen=True)
class ParsedToolCall:
    """One structured tool call parsed from sampled model tokens."""

    id: str
    name: str
    arguments_raw: str
    arguments: dict[str, Any] | None
    parse_error: str | None = None

    def to_openai_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "type": "function",
            "function": {
                "name": self.name,
                "arguments": self.arguments_raw,
            },
        }


@dataclass(frozen=True)
class ParsedAssistantTurn:
    """Structured parse of one sampled assistant turn."""

    tokens: tuple[int, ...]
    logprobs: tuple[float, ...]
    reasoning_text: str
    content_text: str
    tool_calls: tuple[ParsedToolCall, ...]
    raw_messages: tuple[Any, ...]
    parse_error: str | None = None


@dataclass
class TITOSegment:
    """One contiguous, strictly prefix-invariant TITO token stream.

    A single multi-turn conversation (Root or one recursive subagent) stays in one
    `TITOSegment` as long as every subsequent turn extends the exact previous token
    prefix via `renderer.bridge_to_next_turn`. Context compaction or spawning a new
    subagent opens a new `TITOSegment` cleanly.
    """

    segment_index: int
    branch_id: str
    role: BranchRole = "root"
    parent_branch_id: str | None = None
    session_affinity: str | None = None
    tokens: list[int] = field(default_factory=list)
    sampling_logprobs: list[float] = field(default_factory=list)
    loss_mask: list[float] = field(default_factory=list)
    tagged_spans: list[TaggedTokenSpan] = field(default_factory=list)
    folded_from_summary: bool = False
    unknown_tool_turn_indices: set[int] = field(default_factory=set)

    @property
    def total_tokens(self) -> int:
        return len(self.tokens)

    @property
    def trainable_token_count(self) -> int:
        return sum(1 for m in self.loss_mask if m > 0.0)

    @property
    def has_trainable_tokens(self) -> bool:
        return self.trainable_token_count > 0

    def append_span(
        self,
        new_tokens: Sequence[int],
        *,
        kind: SpanKind,
        turn_index: int,
        trainable: bool,
        logprobs: Sequence[float] | None = None,
    ) -> None:
        if not new_tokens:
            return
        n = len(new_tokens)
        if trainable:
            if logprobs is None or len(logprobs) != n:
                raise ValueError(
                    f"Trainable span requires logprobs of length {n}, got "
                    f"{None if logprobs is None else len(logprobs)}"
                )
            lp_list = [float(lp) for lp in logprobs]
            mask_val = 1.0
        else:
            lp_list = [0.0] * n
            mask_val = 0.0

        start = len(self.tokens)
        self.tokens.extend(int(t) for t in new_tokens)
        self.sampling_logprobs.extend(lp_list)
        self.loss_mask.extend([mask_val] * n)
        self.tagged_spans.append(
            TaggedTokenSpan(
                kind=kind,
                start=start,
                end=len(self.tokens),
                turn_index=turn_index,
                trainable=trainable,
            )
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "segment_index": self.segment_index,
            "branch_id": self.branch_id,
            "role": self.role,
            "parent_branch_id": self.parent_branch_id,
            "session_affinity": self.session_affinity,
            "tokens": list(self.tokens),
            "sampling_logprobs": list(self.sampling_logprobs),
            "loss_mask": list(self.loss_mask),
            "tagged_spans": [sp.to_dict() for sp in self.tagged_spans],
            "folded_from_summary": self.folded_from_summary,
            "unknown_tool_turn_indices": sorted(self.unknown_tool_turn_indices),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> TITOSegment:
        return cls(
            segment_index=int(data["segment_index"]),
            branch_id=str(data["branch_id"]),
            role=data.get("role", "root"),
            parent_branch_id=data.get("parent_branch_id"),
            session_affinity=data.get("session_affinity"),
            tokens=[int(t) for t in data["tokens"]],
            sampling_logprobs=[float(lp) for lp in data["sampling_logprobs"]],
            loss_mask=[float(m) for m in data["loss_mask"]],
            tagged_spans=[TaggedTokenSpan.from_dict(sp) for sp in data.get("tagged_spans", [])],
            folded_from_summary=bool(data.get("folded_from_summary", False)),
            unknown_tool_turn_indices={int(i) for i in data.get("unknown_tool_turn_indices", [])},
        )


@dataclass(frozen=True)
class TurnRecord:
    """Auditable per-turn record emitted for every proxied completion."""

    rollout_id: str
    branch_id: str
    segment_index: int
    turn_index: int
    role: BranchRole
    session_affinity: str | None
    tito_hit: bool
    tito_match_mode: Literal["exact", "relaxed_no_reasoning", "miss"]
    tito_miss_reason: str | None
    prefix_tokens_reused: int
    delta_prompt_tokens: int
    total_prompt_tokens: int
    completion_tokens: int
    stop_reason: str
    finish_reason: str
    reasoning_text: str
    content_text: str
    tool_calls: list[dict[str, Any]]
    unknown_tool_names: list[str]
    parse_error: str | None
    requested_model: str | None
    wall_ms: float
    timestamp_utc: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "rollout_id": self.rollout_id,
            "branch_id": self.branch_id,
            "segment_index": self.segment_index,
            "turn_index": self.turn_index,
            "role": self.role,
            "session_affinity": self.session_affinity,
            "tito_hit": self.tito_hit,
            "tito_match_mode": self.tito_match_mode,
            "tito_miss_reason": self.tito_miss_reason,
            "prefix_tokens_reused": self.prefix_tokens_reused,
            "delta_prompt_tokens": self.delta_prompt_tokens,
            "total_prompt_tokens": self.total_prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "stop_reason": self.stop_reason,
            "finish_reason": self.finish_reason,
            "reasoning_text": self.reasoning_text,
            "content_text": self.content_text,
            "tool_calls": self.tool_calls,
            "unknown_tool_names": self.unknown_tool_names,
            "parse_error": self.parse_error,
            "requested_model": self.requested_model,
            "wall_ms": self.wall_ms,
            "timestamp_utc": self.timestamp_utc,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> TurnRecord:
        return cls(
            rollout_id=str(data["rollout_id"]),
            branch_id=str(data["branch_id"]),
            segment_index=int(data["segment_index"]),
            turn_index=int(data["turn_index"]),
            role=data["role"],
            session_affinity=data.get("session_affinity"),
            tito_hit=bool(data["tito_hit"]),
            tito_match_mode=data["tito_match_mode"],
            tito_miss_reason=data.get("tito_miss_reason"),
            prefix_tokens_reused=int(data["prefix_tokens_reused"]),
            delta_prompt_tokens=int(data["delta_prompt_tokens"]),
            total_prompt_tokens=int(data["total_prompt_tokens"]),
            completion_tokens=int(data["completion_tokens"]),
            stop_reason=str(data["stop_reason"]),
            finish_reason=str(data["finish_reason"]),
            reasoning_text=str(data.get("reasoning_text", "")),
            content_text=str(data.get("content_text", "")),
            tool_calls=list(data.get("tool_calls", [])),
            unknown_tool_names=list(data.get("unknown_tool_names", [])),
            parse_error=data.get("parse_error"),
            requested_model=data.get("requested_model"),
            wall_ms=float(data.get("wall_ms", 0.0)),
            timestamp_utc=float(data.get("timestamp_utc", 0.0)),
        )


@dataclass(frozen=True)
class RolloutTelemetry:
    """Aggregate TITO & efficiency telemetry for one rollout."""

    rollout_id: str
    total_turns: int
    root_turns: int
    subagent_turns: int
    compacted_turns: int
    tito_hits: int
    tito_misses: int
    tito_continuation_turns: int
    tito_continuation_hit_rate: float
    prefix_tokens_reused: int
    total_prompt_tokens: int
    total_completion_tokens: int
    effective_kv_reuse_ratio: float
    num_segments: int
    num_trainable_segments: int
    num_branches: int
    compaction_folds: int
    unknown_tool_turns: int
    parse_errors: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "rollout_id": self.rollout_id,
            "total_turns": self.total_turns,
            "root_turns": self.root_turns,
            "subagent_turns": self.subagent_turns,
            "compacted_turns": self.compacted_turns,
            "tito_hits": self.tito_hits,
            "tito_misses": self.tito_misses,
            "tito_continuation_turns": self.tito_continuation_turns,
            "tito_continuation_hit_rate": self.tito_continuation_hit_rate,
            "prefix_tokens_reused": self.prefix_tokens_reused,
            "total_prompt_tokens": self.total_prompt_tokens,
            "total_completion_tokens": self.total_completion_tokens,
            "effective_kv_reuse_ratio": self.effective_kv_reuse_ratio,
            "num_segments": self.num_segments,
            "num_trainable_segments": self.num_trainable_segments,
            "num_branches": self.num_branches,
            "compaction_folds": self.compaction_folds,
            "unknown_tool_turns": self.unknown_tool_turns,
            "parse_errors": self.parse_errors,
        }


@dataclass(frozen=True)
class RolloutResult:
    """Finalized rollout bundle returned by `TITOProxyEngine.finalize_rollout`."""

    rollout_id: str
    segments: list[TITOSegment]
    turns: list[TurnRecord]
    telemetry: RolloutTelemetry
    scope: dict[str, str | int] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "rollout_id": self.rollout_id,
            "scope": dict(self.scope),
            "telemetry": self.telemetry.to_dict(),
            "segments": [seg.to_dict() for seg in self.segments],
            "turns": [turn.to_dict() for turn in self.turns],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> RolloutResult:
        tel = data["telemetry"]
        return cls(
            rollout_id=str(data["rollout_id"]),
            scope=dict(data.get("scope", {})),
            segments=[TITOSegment.from_dict(s) for s in data.get("segments", [])],
            turns=[TurnRecord.from_dict(t) for t in data.get("turns", [])],
            telemetry=RolloutTelemetry(**tel),
        )
