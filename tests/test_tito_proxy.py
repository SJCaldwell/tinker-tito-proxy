"""End-to-end & unit tests for `tinker-tito-proxy` using authentic `Inkling2` tokens."""

from __future__ import annotations

import asyncio
import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import aiohttp
import httpx
import pytest
import tinker
from openai import AsyncOpenAI
from tml_renderers import chat
from tml_renderers.renderers import Inkling2

from tinker_tito_proxy import (
    TITOProxyServer,
    export_rollout_jsonl,
    load_rollout_jsonl,
    prepare_datum_for_loss,
    rollout_to_data,
    segment_to_datum,
)

PRIME_TOOLS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "python_repl",
            "description": "Execute Python code in a persistent IPython REPL.",
            "parameters": {
                "type": "object",
                "properties": {
                    "code": {"type": "string", "description": "Python code to run"},
                    "timeout": {"type": "integer", "description": "Optional timeout seconds"},
                },
                "required": ["code"],
            },
        },
    }
]


@dataclass
class FakeSeq:
    tokens: list[int]
    logprobs: list[float]
    stop_reason: str = "stop"


@dataclass
class FakeSampleResponse:
    sequences: list[FakeSeq]


def render_inkling2_assistant_turn(
    *,
    reasoning: str = "",
    content: str | None = None,
    tool_calls: list[dict[str, Any]] | None = None,
    tools: Sequence[dict[str, Any]] | None = None,
) -> list[int]:
    """Produce authentic `Inkling2` sampled assistant tokens via `render_for_sft`."""
    renderer = Inkling2()
    asst: dict[str, Any] = {"role": "assistant", "content": content}
    if reasoning:
        asst["reasoning_content"] = reasoning
    if tool_calls:
        asst["tool_calls"] = tool_calls
    msgs = chat.MessageList.from_openai_chat_dicts(
        [
            {"role": "system", "content": "stub"},
            {"role": "user", "content": "stub"},
            asst,
        ],
        tools=list(tools) if tools is not None else PRIME_TOOLS,
    )
    sft = renderer.render_for_sft(msgs)[0]
    toks = [int(t) for sp in sft.input_token_spans for t in sp.span.tokens]
    weights = list(sft.per_token_loss_weight_unshifted)
    return [tok for tok, w in zip(toks, weights, strict=True) if w > 0.0]


class ScriptedSamplingClient:
    """Deterministic `SamplingClientLike` recording exact prompt token IDs sent to Tinker."""

    def __init__(
        self,
        turns: Sequence[list[int] | Exception],
        *,
        stop_reasons: Sequence[str] | None = None,
        delay_seconds: float = 0.0,
    ) -> None:
        self._turns = list(turns)
        self._stop_reasons = list(stop_reasons) if stop_reasons else []
        self._delay = delay_seconds
        self._idx = 0
        self.seen_prompts: list[list[int]] = []
        self.seen_params: list[tinker.SamplingParams] = []

    async def sample(
        self,
        prompt: tinker.ModelInput,
        num_samples: int,
        sampling_params: tinker.SamplingParams,
    ) -> FakeSampleResponse:
        assert num_samples == 1
        self.seen_prompts.append(prompt.to_ints())
        self.seen_params.append(sampling_params)
        idx = self._idx
        self._idx += 1
        if self._delay > 0:
            await asyncio.sleep(self._delay)
        item = self._turns[idx]
        if isinstance(item, Exception):
            raise item
        stop_reason = self._stop_reasons[idx] if idx < len(self._stop_reasons) else "stop"
        lps = [-0.25 - 0.001 * (i % 19) for i in range(len(item))]
        return FakeSampleResponse(
            sequences=[FakeSeq(tokens=list(item), logprobs=lps, stop_reason=stop_reason)]
        )


class RoutingSamplingClient:
    """Routes scripted turns by prompt substring (for concurrent Root + Subagent tests)."""

    def __init__(self, queues: dict[str, list[list[int]]], *, delay_seconds: float = 0.02) -> None:
        self._queues = {k: list(v) for k, v in queues.items()}
        self._renderer = Inkling2()
        self._delay = delay_seconds
        self.seen_prompts: list[tuple[str, list[int]]] = []

    async def sample(
        self,
        prompt: tinker.ModelInput,
        num_samples: int,
        sampling_params: tinker.SamplingParams,
    ) -> FakeSampleResponse:
        del num_samples, sampling_params
        toks_in = prompt.to_ints()
        decoded = self._renderer.tokenizer.decode(toks_in)
        matched_key = "root"
        for key in self._queues:
            if key != "root" and key in decoded:
                matched_key = key
                break
        self.seen_prompts.append((matched_key, toks_in))
        if self._delay > 0:
            await asyncio.sleep(self._delay)
        out_toks = self._queues[matched_key].pop(0)
        lps = [-0.3 - 0.002 * (i % 13) for i in range(len(out_toks))]
        return FakeSampleResponse(
            sequences=[FakeSeq(tokens=out_toks, logprobs=lps, stop_reason="stop")]
        )


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("strip_reasoning_on_replay", [False, True])
async def test_5turn_prime_agent_tito_continuity(
    stream: bool, strip_reasoning_on_replay: bool
) -> None:
    """5-turn Root conversation over real HTTP with prime-agent JSON reordering & SSE streaming."""
    scripted_turns = [
        render_inkling2_assistant_turn(
            reasoning="Turn 0: inspect workspace files.",
            tool_calls=[
                {
                    "id": "call_0",
                    "type": "function",
                    "function": {
                        "name": "python_repl",
                        "arguments": json.dumps(
                            {"timeout": 30, "code": "import os; print(os.listdir())"}
                        ),
                    },
                }
            ],
        ),
        render_inkling2_assistant_turn(
            reasoning="Turn 1: read context.txt header.",
            tool_calls=[
                {
                    "id": "call_1",
                    "type": "function",
                    "function": {
                        "name": "python_repl",
                        "arguments": json.dumps({"code": "print(open('context.txt').readline())"}),
                    },
                }
            ],
        ),
        render_inkling2_assistant_turn(
            reasoning="Turn 2: count matching rows.",
            tool_calls=[
                {
                    "id": "call_2",
                    "type": "function",
                    "function": {
                        "name": "python_repl",
                        "arguments": json.dumps({"code": "print(42)"}),
                    },
                }
            ],
        ),
        render_inkling2_assistant_turn(
            reasoning="Turn 3: verify result.",
            tool_calls=[
                {
                    "id": "call_3",
                    "type": "function",
                    "function": {
                        "name": "python_repl",
                        "arguments": json.dumps({"code": "assert 42 == 42; print('ok')"}),
                    },
                }
            ],
        ),
        render_inkling2_assistant_turn(
            reasoning="Turn 4: return final answer.",
            content="ANSWER: 42",
        ),
    ]

    sampler = ScriptedSamplingClient(scripted_turns)
    async with TITOProxyServer(
        renderer=Inkling2(),
        sampling_client=sampler,
        model_label="thinkingmachines/Inkling-2-Mini",
    ) as proxy:
        client = AsyncOpenAI(
            base_url=proxy.rollout_base_url("rollout-5t", run="adv", iter=3),
            api_key="test-key",
            default_headers={"x-session-affinity": "root-sess-1"},
        )
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": "You are prime-agent with python_repl."},
            {"role": "user", "content": "Find the answer in context.txt."},
        ]

        tool_outputs = ["['context.txt']", "header: v1", "42", "ok"]
        cached_tokens_seen: list[int] = []

        for step in range(5):
            kwargs: dict[str, Any] = {
                "model": "thinkingmachines/Inkling-2-Mini",
                "messages": messages,
                "tools": PRIME_TOOLS,
                "max_tokens": 512,
                "temperature": 0.7,
                "stream": stream,
            }
            if stream:
                kwargs["stream_options"] = {"include_usage": True}

            reasoning_out = ""
            content_out = ""
            tool_calls_out: list[dict[str, Any]] = []
            cached_toks = 0

            if not stream:
                resp = await client.chat.completions.create(**kwargs)
                msg = resp.choices[0].message
                reasoning_out = getattr(msg, "reasoning_content", "") or ""
                content_out = msg.content or ""
                if msg.tool_calls:
                    for tc in msg.tool_calls:
                        tool_calls_out.append(
                            {
                                "id": tc.id,
                                "type": "function",
                                "function": {
                                    "name": tc.function.name,
                                    "arguments": tc.function.arguments,
                                },
                            }
                        )
                assert resp.usage is not None
                details = getattr(resp.usage, "prompt_tokens_details", None)
                cached_toks = int(getattr(details, "cached_tokens", 0) or 0)
            else:
                stream_resp = await client.chat.completions.create(**kwargs)
                async for chunk in stream_resp:
                    if chunk.usage is not None:
                        details = getattr(chunk.usage, "prompt_tokens_details", None)
                        cached_toks = int(getattr(details, "cached_tokens", 0) or 0)
                    if not chunk.choices:
                        continue
                    delta = chunk.choices[0].delta
                    rc = getattr(delta, "reasoning_content", None)
                    if rc:
                        reasoning_out += rc
                    if delta.content:
                        content_out += delta.content
                    if delta.tool_calls:
                        for tc in delta.tool_calls:
                            tool_calls_out.append(
                                {
                                    "id": tc.id,
                                    "type": "function",
                                    "function": {
                                        "name": tc.function.name,
                                        "arguments": tc.function.arguments,
                                    },
                                }
                            )

            cached_tokens_seen.append(cached_toks)
            assert f"Turn {step}:" in reasoning_out

            # Simulate prime-agent's convert.rs re-serializing assistant message:
            # - JSON keys sorted alphabetically with different whitespace
            # - content=None when tool_calls are present
            # - optionally omitting reasoning_content
            replayed_asst: dict[str, Any] = {
                "role": "assistant",
                "content": content_out if content_out else None,
            }
            if not strip_reasoning_on_replay and reasoning_out:
                replayed_asst["reasoning_content"] = reasoning_out
            if tool_calls_out:
                reordered = []
                for tc in tool_calls_out:
                    parsed_args = json.loads(tc["function"]["arguments"])
                    reordered.append(
                        {
                            "id": tc["id"],
                            "type": "function",
                            "function": {
                                "name": tc["function"]["name"],
                                "arguments": json.dumps(parsed_args, sort_keys=True, indent=2),
                            },
                        }
                    )
                replayed_asst["tool_calls"] = reordered

            messages.append(replayed_asst)
            if step < 4:
                assert len(tool_calls_out) == 1
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tool_calls_out[0]["id"],
                        "content": tool_outputs[step],
                    }
                )
            else:
                assert content_out.strip() == "ANSWER: 42"

        result = proxy.finalize_rollout("rollout-5t")

    # 1. Verify strict 100% TITO prefix continuity across all 5 turns -> 1 single packed segment!
    assert len(result.segments) == 1
    seg = result.segments[0]
    assert seg.role == "root"
    assert result.telemetry.total_turns == 5
    assert result.telemetry.tito_hits == 4
    assert result.telemetry.tito_continuation_hit_rate == 1.0
    assert result.telemetry.effective_kv_reuse_ratio > 0.70
    assert cached_tokens_seen[0] == 0
    assert all(c > 0 for c in cached_tokens_seen[1:])

    # 2. Verify exact token-for-token prefix invariance on every prompt sent to Tinker!
    for i in range(4):
        prev_prompt = sampler.seen_prompts[i]
        prev_sampled = scripted_turns[i]
        next_prompt = sampler.seen_prompts[i + 1]
        expected_prefix = prev_prompt + prev_sampled
        assert next_prompt[: len(expected_prefix)] == expected_prefix

    # 3. Verify Datum shifted alignment & turn-level advantages!
    expected_trainable = sum(len(t) for t in scripted_turns)
    assert seg.trainable_token_count == expected_trainable
    turn_advs = {0: -1.0, 1: 0.2, 2: 0.5, 3: 0.8, 4: 1.5}
    datums = rollout_to_data(result, advantage=0.0, turn_advantages=turn_advs)
    assert len(datums) == 1
    d = datums[0]
    mask = d.loss_fn_inputs["mask"].data
    advs = d.loss_fn_inputs["advantages"].data
    lps = d.loss_fn_inputs["logprobs"].data
    assert sum(1 for m in mask if m > 0.0) == expected_trainable
    # Every non-trainable token has strictly 0.0 advantage and 0.0 logprob
    for m, a, lp in zip(mask, advs, lps, strict=True):
        if m == 0.0:
            assert a == 0.0
            assert lp == 0.0
        else:
            assert lp < 0.0
    # Check distinct per-turn advantages were applied
    nonzero_adv_set = {round(a, 4) for m, a in zip(mask, advs, strict=True) if m > 0.0}
    assert nonzero_adv_set == {-1.0, 0.2, 0.5, 0.8, 1.5}

    # Verify GSPO preparation swaps mask -> sequence_ratio_mask
    gspo_datum = prepare_datum_for_loss(d, "gspo")
    assert "mask" not in gspo_datum.loss_fn_inputs
    assert "sequence_ratio_mask" in gspo_datum.loss_fn_inputs


@pytest.mark.asyncio
async def test_concurrent_root_and_rlm_subagents() -> None:
    """Root spawns 2 concurrent RLM Depth-1 subagents hitting the same rollout endpoint."""
    queues = {
        "root": [
            render_inkling2_assistant_turn(
                reasoning="Root T0: spawn child A and child B.",
                tool_calls=[
                    {
                        "id": "root_c0",
                        "type": "function",
                        "function": {
                            "name": "python_repl",
                            "arguments": json.dumps(
                                {"code": "rlm.spawn_many(['A', 'B']); await rlm.end_turn()"}
                            ),
                        },
                    }
                ],
            ),
            render_inkling2_assistant_turn(
                reasoning="Root T1: synthesize child A and B.",
                content="ANSWER: A+B",
            ),
        ],
        "CHILD_A_TASK": [
            render_inkling2_assistant_turn(
                reasoning="Child A T0: run python.",
                tool_calls=[
                    {
                        "id": "ca_0",
                        "type": "function",
                        "function": {
                            "name": "python_repl",
                            "arguments": json.dumps({"code": "print('A')"}),
                        },
                    }
                ],
            ),
            render_inkling2_assistant_turn(reasoning="Child A T1: done.", content="A_DONE"),
        ],
        "CHILD_B_TASK": [
            render_inkling2_assistant_turn(
                reasoning="Child B T0: run python.",
                tool_calls=[
                    {
                        "id": "cb_0",
                        "type": "function",
                        "function": {
                            "name": "python_repl",
                            "arguments": json.dumps({"code": "print('B')"}),
                        },
                    }
                ],
            ),
            render_inkling2_assistant_turn(reasoning="Child B T1: done.", content="B_DONE"),
        ],
    }

    sampler = RoutingSamplingClient(queues, delay_seconds=0.02)
    async with TITOProxyServer(
        renderer=Inkling2(),
        sampling_client=sampler,
        model_label="thinkingmachines/Inkling-2-Mini",
    ) as proxy:
        base_url = proxy.rollout_base_url("rlm-rollout")

        async def run_child(tag: str, sess: str) -> str:
            c = AsyncOpenAI(
                base_url=base_url,
                api_key="k",
                default_headers={"x-session-affinity": sess},
            )
            msgs: list[dict[str, Any]] = [
                {"role": "system", "content": "You are a Depth-1 RLM subagent."},
                {"role": "user", "content": f"Solve {tag}"},
            ]
            r0 = await c.chat.completions.create(
                model="thinkingmachines/Inkling-2-Mini", messages=msgs, tools=PRIME_TOOLS
            )
            m0 = r0.choices[0].message
            msgs.append(
                {
                    "role": "assistant",
                    "reasoning_content": getattr(m0, "reasoning_content", "") or "",
                    "content": m0.content,
                    "tool_calls": [
                        {
                            "id": tc.id,
                            "type": "function",
                            "function": {
                                "name": tc.function.name,
                                "arguments": tc.function.arguments,
                            },
                        }
                        for tc in (m0.tool_calls or [])
                    ],
                }
            )
            msgs.append({"role": "tool", "tool_call_id": m0.tool_calls[0].id, "content": tag})
            r1 = await c.chat.completions.create(
                model="thinkingmachines/Inkling-2-Mini", messages=msgs, tools=PRIME_TOOLS
            )
            return r1.choices[0].message.content or ""

        root_client = AsyncOpenAI(
            base_url=base_url,
            api_key="k",
            default_headers={"x-session-affinity": "root-main"},
        )
        root_msgs: list[dict[str, Any]] = [
            {"role": "system", "content": "You are prime-agent root."},
            {"role": "user", "content": "Solve combined task."},
        ]
        r0 = await root_client.chat.completions.create(
            model="thinkingmachines/Inkling-2-Mini", messages=root_msgs, tools=PRIME_TOOLS
        )
        m0 = r0.choices[0].message
        root_msgs.append(
            {
                "role": "assistant",
                "reasoning_content": getattr(m0, "reasoning_content", "") or "",
                "content": m0.content,
                "tool_calls": [
                    {
                        "id": tc.id,
                        "type": "function",
                        "function": {"name": tc.function.name, "arguments": tc.function.arguments},
                    }
                    for tc in (m0.tool_calls or [])
                ],
            }
        )

        # Spawn both Depth-1 subagents concurrently!
        res_a, res_b = await asyncio.gather(
            run_child("CHILD_A_TASK", "child-a-sess"),
            run_child("CHILD_B_TASK", "child-b-sess"),
        )
        assert res_a == "A_DONE"
        assert res_b == "B_DONE"

        # Root resumes with tool result + child completion notice in one turn
        root_msgs.append(
            {"role": "tool", "tool_call_id": m0.tool_calls[0].id, "content": "Spawned 2 children."}
        )
        root_msgs.append({"role": "user", "content": f"Subagent results: {res_a}, {res_b}"})
        r1 = await root_client.chat.completions.create(
            model="thinkingmachines/Inkling-2-Mini", messages=root_msgs, tools=PRIME_TOOLS
        )
        assert r1.choices[0].message.content == "ANSWER: A+B"

        result = proxy.finalize_rollout("rlm-rollout")

    # 3 distinct clean segments: 1 root + 2 subagents, ALL with 100% TITO hit rate on continuations!
    assert len(result.segments) == 3
    roles = [s.role for s in result.segments]
    assert roles.count("root") == 1
    assert roles.count("subagent") == 2
    assert result.telemetry.total_turns == 6
    assert result.telemetry.tito_hits == 3  # Root T1, Child A T1, Child B T1
    assert result.telemetry.tito_continuation_hit_rate == 1.0

    # Root-only Datum export excludes subagent segments by default
    root_datums = rollout_to_data(result, advantage=1.0, include_subagents=False)
    all_datums = rollout_to_data(result, advantage=1.0, include_subagents=True)
    assert len(root_datums) == 1
    assert len(all_datums) == 3


@pytest.mark.asyncio
async def test_compaction_fold_and_branch_forking() -> None:
    """Mid-episode compaction opens a clean `compacted` segment; forking masks shared ancestors."""
    t0 = render_inkling2_assistant_turn(
        reasoning="Step 0",
        tool_calls=[
            {
                "id": "c0",
                "type": "function",
                "function": {"name": "python_repl", "arguments": json.dumps({"code": "x = 1"})},
            }
        ],
    )
    t1_a = render_inkling2_assistant_turn(reasoning="Step 1A", content="Branch A")
    t1_b = render_inkling2_assistant_turn(reasoning="Step 1B", content="Branch B")
    t_sum = render_inkling2_assistant_turn(
        reasoning="Summarizing", content="Summary: x=1 in python_repl.", tools=[]
    )
    t_post_0 = render_inkling2_assistant_turn(
        reasoning="Post-fold T0",
        tool_calls=[
            {
                "id": "c_post",
                "type": "function",
                "function": {"name": "python_repl", "arguments": json.dumps({"code": "print(x)"})},
            }
        ],
    )
    t_post_1 = render_inkling2_assistant_turn(reasoning="Post-fold T1", content="ANSWER: 1")

    sampler = ScriptedSamplingClient([t0, t1_a, t1_b, t_sum, t_post_0, t_post_1])
    async with TITOProxyServer(
        renderer=Inkling2(),
        sampling_client=sampler,
        model_label="thinkingmachines/Inkling-2-Mini",
    ) as proxy:
        client = AsyncOpenAI(
            base_url=proxy.rollout_base_url("fold-fork"),
            api_key="k",
            default_headers={"x-session-affinity": "root-1"},
        )
        base_msgs: list[dict[str, Any]] = [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "solve"},
        ]
        r0 = await client.chat.completions.create(
            model="thinkingmachines/Inkling-2-Mini", messages=base_msgs, tools=PRIME_TOOLS
        )
        m0 = r0.choices[0].message
        asst0 = {
            "role": "assistant",
            "reasoning_content": getattr(m0, "reasoning_content", "") or "",
            "content": m0.content,
            "tool_calls": [
                {
                    "id": tc.id,
                    "type": "function",
                    "function": {"name": tc.function.name, "arguments": tc.function.arguments},
                }
                for tc in (m0.tool_calls or [])
            ],
        }

        # Branch A from Turn 0
        await client.chat.completions.create(
            model="thinkingmachines/Inkling-2-Mini",
            messages=[
                *base_msgs,
                asst0,
                {"role": "tool", "tool_call_id": "c0", "content": "out_A"},
            ],
            tools=PRIME_TOOLS,
        )
        # Branch B forked from Turn 0 (different tool output)
        await client.chat.completions.create(
            model="thinkingmachines/Inkling-2-Mini",
            messages=[
                *base_msgs,
                asst0,
                {"role": "tool", "tool_call_id": "c0", "content": "out_B"},
            ],
            tools=PRIME_TOOLS,
        )

        # Compaction summarizer meta-call (prime-agent sends tools=None + summarizer system prompt)
        sum_resp = await client.chat.completions.create(
            model="thinkingmachines/Inkling-2-Mini",
            messages=[
                {
                    "role": "system",
                    "content": "You are a context summarization assistant. ONLY output the structured summary.",
                },
                {"role": "user", "content": "Summarize the conversation so far."},
            ],
        )
        assert sum_resp.choices[0].message.content

        # Compaction fold!
        post_msgs: list[dict[str, Any]] = [
            {"role": "system", "content": "sys"},
            {
                "role": "user",
                "content": "[compaction-summary]\n\nThe conversation history before this point was compacted.\n<summary>x=1 in repl</summary>",
            },
        ]
        rp0 = await client.chat.completions.create(
            model="thinkingmachines/Inkling-2-Mini", messages=post_msgs, tools=PRIME_TOOLS
        )
        mp0 = rp0.choices[0].message
        post_msgs.append(
            {
                "role": "assistant",
                "reasoning_content": getattr(mp0, "reasoning_content", "") or "",
                "content": mp0.content,
                "tool_calls": [
                    {
                        "id": tc.id,
                        "type": "function",
                        "function": {"name": tc.function.name, "arguments": tc.function.arguments},
                    }
                    for tc in (mp0.tool_calls or [])
                ],
            }
        )
        post_msgs.append({"role": "tool", "tool_call_id": mp0.tool_calls[0].id, "content": "1"})
        rp1 = await client.chat.completions.create(
            model="thinkingmachines/Inkling-2-Mini", messages=post_msgs, tools=PRIME_TOOLS
        )
        assert rp1.choices[0].message.content == "ANSWER: 1"

        result = proxy.finalize_rollout("fold-fork")

    assert len(result.segments) == 4  # root, fork, auxiliary summarizer, compacted
    root_seg, fork_seg, aux_seg, comp_seg = result.segments
    assert root_seg.trainable_token_count == len(t0) + len(t1_a)
    # Forked segment must NOT double-train Turn 0's assistant tokens!
    assert fork_seg.trainable_token_count == len(t1_b)
    assert aux_seg.role == "auxiliary"
    assert comp_seg.role == "compacted"
    assert comp_seg.folded_from_summary is True
    assert comp_seg.trainable_token_count == len(t_post_0) + len(t_post_1)
    assert result.telemetry.compaction_folds == 1
    assert result.telemetry.tito_continuation_hit_rate == 1.0
    # Auxiliary summarizer is excluded from Root RL Datums by default!
    datums_default = rollout_to_data(result, advantage=1.0)
    datums_with_aux = rollout_to_data(result, advantage=1.0, include_auxiliary=True)
    assert len(datums_default) == 3
    assert len(datums_with_aux) == 4


@pytest.mark.asyncio
async def test_unknown_tool_overflow_parse_error_and_jsonl_roundtrip(tmp_path: Path) -> None:
    """Unknown tool tagging, overflow 400 rollback, malformed tokens resilience, HTTP controls, JSONL."""
    # Turn 0: hallucinates `bash` instead of `python_repl`
    bad_tool_turn = render_inkling2_assistant_turn(
        reasoning="Oops calling bash",
        tool_calls=[
            {
                "id": "call_bad",
                "type": "function",
                "function": {"name": "bash", "arguments": json.dumps({"cmd": "ls"})},
            }
        ],
    )
    # Turn 1: context overflow error from Tinker (must not corrupt segment!)
    overflow_err = tinker.BadRequestError(
        "Prompt length plus max_tokens exceeds the model's context window: 70000 prompt tokens + 4096 max_tokens > 65536.",
        response=httpx.Response(400, request=httpx.Request("POST", "https://tinker.test/sample")),
        body=None,
    )
    # Turn 2 (retry after compaction): truncated / unparseable raw tokens
    truncated_tokens = bad_tool_turn[: max(3, len(bad_tool_turn) // 3)]

    sampler = ScriptedSamplingClient(
        [bad_tool_turn, overflow_err, truncated_tokens],
        stop_reasons=["stop", "stop", "length"],
    )
    jsonl_path = tmp_path / "rollouts.jsonl"

    async with TITOProxyServer(
        renderer=Inkling2(),
        sampling_client=sampler,
        model_label="thinkingmachines/Inkling-2-Mini",
        auth_token="secret-tok",
        export_jsonl_path=jsonl_path,
    ) as proxy:
        # Unauthenticated request must return 401
        async with aiohttp.ClientSession() as http:
            async with http.get(f"http://127.0.0.1:{proxy.port}/healthz") as resp:
                assert resp.status == 200
            async with http.get(f"http://127.0.0.1:{proxy.port}/v1/models") as resp:
                assert resp.status == 401
            async with http.get(
                f"http://127.0.0.1:{proxy.port}/v1/models",
                headers={"Authorization": "Bearer secret-tok"},
            ) as resp:
                assert resp.status == 200
                data = await resp.json()
                assert data["data"][0]["id"] == "thinkingmachines/Inkling-2-Mini"

        client = AsyncOpenAI(
            base_url=proxy.rollout_base_url("edge-case"),
            api_key="secret-tok",
        )
        msgs: list[dict[str, Any]] = [
            {"role": "developer", "content": "You are prime-agent."},
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "Run ls", "cache_control": {"type": "ephemeral"}}
                ],
            },
        ]
        r0 = await client.chat.completions.create(
            model="thinkingmachines/Inkling-2-Mini", messages=msgs, tools=PRIME_TOOLS
        )
        assert r0.choices[0].message.tool_calls[0].function.name == "bash"

        # Trigger context overflow -> must surface as HTTP 400 "prompt is too long"
        msgs.append(
            {
                "role": "assistant",
                "reasoning_content": getattr(r0.choices[0].message, "reasoning_content", "") or "",
                "content": None,
                "tool_calls": [
                    {
                        "id": "call_bad",
                        "type": "function",
                        "function": {"name": "bash", "arguments": json.dumps({"cmd": "ls"})},
                    }
                ],
            }
        )
        msgs.append(
            {"role": "tool", "tool_call_id": "call_bad", "content": "Error: tool bash not found"}
        )
        with pytest.raises(Exception) as exc_info:
            await client.chat.completions.create(
                model="thinkingmachines/Inkling-2-Mini", messages=msgs, tools=PRIME_TOOLS
            )
        assert "prompt is too long" in str(exc_info.value).lower()

        # Verify Turn 0 segment was NOT polluted by the aborted Turn 1!
        async with (
            aiohttp.ClientSession() as http,
            http.get(
                f"http://127.0.0.1:{proxy.port}/tito/rollouts/edge-case/summary",
                headers={"x-api-key": "secret-tok"},
            ) as resp,
        ):
            assert resp.status == 200
            summary = await resp.json()
            assert summary["total_turns"] == 1
            assert summary["unknown_tool_turns"] == 1

        # Now send truncated retry -> must succeed without crashing even if parse_tokens fails
        r2 = await client.chat.completions.create(
            model="thinkingmachines/Inkling-2-Mini", messages=msgs, tools=PRIME_TOOLS
        )
        assert r2.choices[0].finish_reason == "length"

        # Finalize via HTTP control endpoint (auto-exports to jsonl_path!)
        async with (
            aiohttp.ClientSession() as http,
            http.post(
                f"http://127.0.0.1:{proxy.port}/tito/rollouts/edge-case/finalize",
                headers={"Authorization": "Bearer secret-tok"},
            ) as resp,
        ):
            assert resp.status == 200
            payload = await resp.json()
            assert payload["telemetry"]["total_turns"] == 2
            assert payload["telemetry"]["tito_hits"] == 1

    # Verify JSONL reload & unknown-tool penalty clamping
    loaded = load_rollout_jsonl(jsonl_path)
    assert len(loaded) == 1
    seg = loaded[0].segments[0]
    assert seg.unknown_tool_turn_indices == {0}
    datum = segment_to_datum(seg, advantage=+0.8, unknown_tool_turn_penalty=1.0)
    # Turn 0 assistant tokens must be clamped to -1.0 while Turn 1 stays +0.8
    adv_vals = {
        round(a, 3)
        for a, m in zip(
            datum.loss_fn_inputs["advantages"].data,
            datum.loss_fn_inputs["mask"].data,
            strict=True,
        )
        if m > 0.0
    }
    assert -1.0 in adv_vals
    assert 0.8 in adv_vals

    # Verify standalone export_rollout_jsonl overwrite roundtrip
    out2 = tmp_path / "copy.jsonl"
    export_rollout_jsonl(loaded, out2, append=False)
    assert len(load_rollout_jsonl(out2)) == 1


@pytest.mark.asyncio
async def test_hotswap_sampler_tool_choice_none_and_prime_models_json() -> None:
    """Verify sampler hot-swap between steps, tool_choice='none', and prime-agent models.json."""
    turn_v1 = render_inkling2_assistant_turn(
        reasoning="v1 thinks",
        tool_calls=[
            {
                "id": "call_0",
                "type": "function",
                "function": {"name": "python_repl", "arguments": json.dumps({"code": "print(1)"})},
            }
        ],
    )
    turn_v2 = render_inkling2_assistant_turn(reasoning="v2 thinks", content="ANSWER: v2")

    sampler_v1 = ScriptedSamplingClient([turn_v1])
    sampler_v2 = ScriptedSamplingClient([turn_v2])

    async with TITOProxyServer(
        renderer=Inkling2(),
        sampling_client=sampler_v1,
        model_label="thinkingmachines/Inkling-2-Mini",
        sampler_swap_fn=lambda mp, bm: asyncio.sleep(0, result=sampler_v2),
    ) as proxy:
        models_cfg = json.loads(proxy.build_prime_models_json("step1-r0", iter=1))
        prov = models_cfg["providers"]["tinker-tito"]
        assert "/r/rollout_id/step1-r0/iter/1/v1" in prov["baseUrl"]
        assert prov["models"][0]["compat"]["sendSessionAffinityHeaders"] is True
        assert prov["models"][0]["compat"]["requiresReasoningContentOnAssistantMessages"] is True

        # tool_choice="none" suppresses tool calls even if the model emitted tool markup
        c1 = AsyncOpenAI(base_url=proxy.rollout_base_url("step1-r0"), api_key="k")
        r1 = await c1.chat.completions.create(
            model="thinkingmachines/Inkling-2-Mini",
            messages=[{"role": "user", "content": "Say hi without tools."}],
            tools=PRIME_TOOLS,
            tool_choice="none",
        )
        assert not r1.choices[0].message.tool_calls
        assert r1.choices[0].finish_reason == "stop"
        proxy.discard_rollout("step1-r0")

        # Hot-swap to updated weights over HTTP control endpoint without restarting the server
        async with (
            aiohttp.ClientSession() as http,
            http.post(
                f"http://127.0.0.1:{proxy.port}/tito/model_path",
                json={"model_path": "tinker://step-2-sampler"},
            ) as resp,
        ):
            assert resp.status == 200
            body = await resp.json()
            assert body["ok"] is True
            assert body["model_path"] == "tinker://step-2-sampler"

        c2 = AsyncOpenAI(base_url=proxy.rollout_base_url("step2-r0"), api_key="k")
        r2 = await c2.chat.completions.create(
            model="thinkingmachines/Inkling-2-Mini",
            messages=[{"role": "user", "content": "Step 2 prompt"}],
            tools=PRIME_TOOLS,
        )
        assert r2.choices[0].message.content == "ANSWER: v2"
        res2 = proxy.finalize_rollout("step2-r0")
        assert res2.telemetry.total_turns == 1
        assert len(sampler_v2.seen_prompts) == 1
