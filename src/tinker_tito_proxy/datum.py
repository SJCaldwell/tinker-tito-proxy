"""Tinker `Datum` encoding and JSONL serialization for captured TITO rollouts."""

from __future__ import annotations

import json
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path

import tinker

from tinker_tito_proxy.types import RolloutResult, TITOSegment


def segment_to_datum(
    segment: TITOSegment,
    advantage: float,
    *,
    unknown_tool_turn_penalty: float = 0.0,
    turn_advantages: Mapping[int, float] | None = None,
) -> tinker.Datum:
    """Convert one `TITOSegment` into a right-shifted input / left-shifted target `tinker.Datum`.

    Shifted alignment (identical to `inkling-prime-rl` and `tinker-cookbook`):
        model_input[t]   = tokens[t]                  for t = 0 .. N-2
        target_tokens[t] = tokens[t + 1]              for t = 0 .. N-2
        logprobs[t]      = sampling_logprobs[t + 1]   (0.0 where mask[t] == 0.0)
        mask[t]          = loss_mask[t + 1]           (1.0 strictly on trainable assistant tokens)
        advantages[t]    = turn_advantages[span.turn_index] (when provided) or `advantage`,
                           optionally clamped to <= -abs(unknown_tool_turn_penalty) on turns in
                           `unknown_tool_turn_indices`, and strictly 0.0 where mask == 0.0.
    """
    if len(segment.tokens) < 2:
        raise ValueError("TITOSegment must contain at least 2 tokens")
    if not (len(segment.tokens) == len(segment.sampling_logprobs) == len(segment.loss_mask)):
        raise ValueError(
            "TITOSegment tokens, sampling_logprobs, and loss_mask must have identical lengths"
        )

    model_input_tokens = segment.tokens[:-1]
    target_tokens = segment.tokens[1:]
    shifted_mask = [float(m) for m in segment.loss_mask[1:]]
    shifted_logprobs = [
        float(lp) if m > 0.0 else 0.0
        for lp, m in zip(segment.sampling_logprobs[1:], shifted_mask, strict=True)
    ]

    penalty = abs(float(unknown_tool_turn_penalty))
    has_per_turn = bool(turn_advantages) or (
        penalty > 0.0 and bool(segment.unknown_tool_turn_indices)
    )
    if has_per_turn:
        per_tok_adv = [float(advantage)] * len(segment.tokens)
        for span in segment.tagged_spans:
            if not span.trainable:
                continue
            t_adv = (
                float(turn_advantages[span.turn_index])
                if (turn_advantages is not None and span.turn_index in turn_advantages)
                else float(advantage)
            )
            if penalty > 0.0 and span.turn_index in segment.unknown_tool_turn_indices:
                t_adv = min(t_adv, -penalty)
            for idx in range(span.start, span.end):
                per_tok_adv[idx] = t_adv
        shifted_advantages = [
            adv if m > 0.0 else 0.0 for adv, m in zip(per_tok_adv[1:], shifted_mask, strict=True)
        ]
    else:
        shifted_advantages = [float(advantage) if m > 0.0 else 0.0 for m in shifted_mask]

    n = len(target_tokens)
    return tinker.Datum(
        model_input=tinker.ModelInput.from_ints(model_input_tokens),
        loss_fn_inputs={
            "target_tokens": tinker.TensorData(data=target_tokens, dtype="int64", shape=[n]),
            "logprobs": tinker.TensorData(data=shifted_logprobs, dtype="float32", shape=[n]),
            "advantages": tinker.TensorData(data=shifted_advantages, dtype="float32", shape=[n]),
            "mask": tinker.TensorData(data=shifted_mask, dtype="float32", shape=[n]),
        },
    )


def strip_mask(datum: tinker.Datum) -> tinker.Datum:
    """Return a copy of `datum` without the local-only `mask` tensor before sending to Tinker."""
    return tinker.Datum(
        model_input=datum.model_input,
        loss_fn_inputs={k: v for k, v in datum.loss_fn_inputs.items() if k != "mask"},
    )


def prepare_datum_for_loss(datum: tinker.Datum, loss_fn: str) -> tinker.Datum:
    """Adapt local `mask` tensor for Tinker's built-in RL loss functions."""
    if loss_fn == "gspo":
        inputs = {k: v for k, v in datum.loss_fn_inputs.items() if k != "mask"}
        if "mask" in datum.loss_fn_inputs:
            inputs["sequence_ratio_mask"] = datum.loss_fn_inputs["mask"]
        return tinker.Datum(model_input=datum.model_input, loss_fn_inputs=inputs)
    return strip_mask(datum)


def rollout_to_data(
    rollout: RolloutResult | Sequence[TITOSegment],
    advantage: float,
    *,
    include_subagents: bool = False,
    include_auxiliary: bool = False,
    unknown_tool_turn_penalty: float = 0.0,
    turn_advantages: Mapping[int, float] | None = None,
    loss_fn: str | None = None,
) -> list[tinker.Datum]:
    """Encode all trainable segments of a captured rollout into `tinker.Datum` objects.

    By default (`include_subagents=False`, `include_auxiliary=False`), only `"root"` and
    `"compacted"` segments are encoded so Root-only RL never trains on recursive child
    subagent completions or internal compaction-summarizer calls unless explicitly opted in.
    """
    segments = rollout.segments if isinstance(rollout, RolloutResult) else list(rollout)
    datums: list[tinker.Datum] = []
    for seg in segments:
        if not seg.has_trainable_tokens or len(seg.tokens) < 2:
            continue
        if not include_subagents and seg.role == "subagent":
            continue
        if not include_auxiliary and seg.role == "auxiliary":
            continue
        datum = segment_to_datum(
            seg,
            advantage,
            unknown_tool_turn_penalty=unknown_tool_turn_penalty,
            turn_advantages=turn_advantages if seg.role in ("root", "compacted") else None,
        )
        if loss_fn is not None:
            datum = prepare_datum_for_loss(datum, loss_fn)
        datums.append(datum)
    return datums


def export_rollout_jsonl(
    results: RolloutResult | Iterable[RolloutResult],
    path: str | Path,
    *,
    append: bool = True,
) -> Path:
    """Write one or more `RolloutResult` objects to a JSONL trace file."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    items = [results] if isinstance(results, RolloutResult) else list(results)
    mode = "a" if append else "w"
    with target.open(mode, encoding="utf-8") as fh:
        for item in items:
            fh.write(json.dumps(item.to_dict(), ensure_ascii=False) + "\n")
    return target


def load_rollout_jsonl(path: str | Path) -> list[RolloutResult]:
    """Load `RolloutResult` records previously written by `export_rollout_jsonl`."""
    target = Path(path)
    out: list[RolloutResult] = []
    with target.open("r", encoding="utf-8") as fh:
        for line in fh:
            stripped = line.strip()
            if not stripped:
                continue
            out.append(RolloutResult.from_dict(json.loads(stripped)))
    return out
