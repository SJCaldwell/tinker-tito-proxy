"""Stateful conversation-tree TITO (Tokens-In, Tokens-Out) proxy for Tinker."""

from tinker_tito_proxy.datum import (
    export_rollout_jsonl,
    load_rollout_jsonl,
    prepare_datum_for_loss,
    rollout_to_data,
    segment_to_datum,
    strip_mask,
)
from tinker_tito_proxy.server import TITOProxyServer, make_app
from tinker_tito_proxy.tree import TITOProxyEngine
from tinker_tito_proxy.types import (
    BranchRole,
    ParsedAssistantTurn,
    ParsedToolCall,
    RolloutResult,
    RolloutTelemetry,
    SampledSequenceLike,
    SampleResponseLike,
    SamplingClientLike,
    SpanKind,
    TaggedTokenSpan,
    TITOSegment,
    TurnRecord,
)

__all__ = [
    "BranchRole",
    "ParsedAssistantTurn",
    "ParsedToolCall",
    "RolloutResult",
    "RolloutTelemetry",
    "SampleResponseLike",
    "SampledSequenceLike",
    "SamplingClientLike",
    "SpanKind",
    "TITOProxyEngine",
    "TITOProxyServer",
    "TITOSegment",
    "TaggedTokenSpan",
    "TurnRecord",
    "export_rollout_jsonl",
    "load_rollout_jsonl",
    "make_app",
    "prepare_datum_for_loss",
    "rollout_to_data",
    "segment_to_datum",
    "strip_mask",
]
