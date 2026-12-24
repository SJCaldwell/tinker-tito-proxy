# tinker-tito-proxy

Stateful conversation-tree **Tokens-In, Tokens-Out (TITO)** OpenAI-compatible HTTP proxy for training unmodified black-box agent harnesses—especially Prime Intellect's [`prime-agent`](https://github.com/PrimeIntellect-ai/prime-agent)—directly on Thinking Machines' **Tinker** RL, SFT, and distillation stack.

## Why this exists

Stateless chat proxies (including `tinker_cookbook/capture/proxy`) re-tokenize the entire `messages[]` history from strings on every turn. For multi-turn RLM harnesses like `prime-agent`, that creates three problems:

1. **Retokenization breaks prefix merging ($O(T^2)$ Tinker billing & KV-cache misses):** Any JSON key-reordering from Rust `serde_json`, `tool_call.id` normalization, or stripped `<think>` block causes Turn $k$'s prompt tokens to diverge from Turn $k-1$'s `prompt + sampled` tokens—splitting a 20-turn episode into 20 separate training `Datum`s instead of 1 packed `Datum`.
2. **Concurrent recursive subagents (`rlm.spawn_many()`):** `prime-agent` fires parallel Depth-1 subagent calls against the same OpenAI endpoint. A flat turn list conflates Root and Subagent turns and makes Root-only RL or turn-level credit assignment awkward.
3. **Missing `reasoning_content` wire support:** `prime-agent`'s `openai_completions` provider reads `delta.reasoning_content` on SSE streams and replays `reasoning_content` (and `x-session-affinity` headers) across turns.

`tinker-tito-proxy` solves all three while requiring **zero changes** to `prime-agent` and **zero REPL re-implementation**.

## How it works

```
unmodified prime-agent (local or Modal sandbox)
  │  POST /r/rollout_id/<id>/v1/chat/completions  (SSE + reasoning_content + tools)
  ▼
TITOProxyEngine (per-rollout conversation prefix tree)
  ├─ Cache HIT (normal next turn on Root or any recursive Subagent):
  │    bridge ONLY new tool/user messages via `renderer.bridge_to_next_turn(...)`
  │    assert strict prefix invariance: full_tokens[:len(prev)] == prev
  │    → 1 packed TITOSegment per branch, full sampler KV-cache reuse
  ├─ Fork HIT (retry/branch from an earlier turn):
  │    open forked TITOSegment with ancestor prefix masked (loss_mask = 0.0)
  └─ Cache MISS (Root Turn 0, new recursive Subagent, or Context Compaction):
       render cleanly via `renderer.render_for_completion(...)`, classify branch role
  │
  ▼
Tinker SamplingClient.sample(...)  ──▶ exact tokens + exact behavior logprobs
  │
  ▼
finalize_rollout(rollout_id)  ──▶ RolloutResult (TITOSegments, TurnRecords, RolloutTelemetry)
  │
  ▼
rollout_to_data(...)  ──▶ list[tinker.Datum] (Root-only by default, turn-level advantages ready)
```

### Key features

- **Strict TITO invariance:** Uses `tml_renderers`'s `bridge_to_next_turn` and asserts token-for-token prefix equality at every turn boundary. If a renderer rewrites a prefix (e.g., strips prior thinking), the engine seals the old segment and opens a fresh segment instead of silently corrupting masks or logprobs.
- **Resilient canonical matching:** Normalizes `developer` → `system`, flattens text content blocks (ignoring `cache_control`), sorts tool-call JSON keys, and supports a relaxed fallback hash when a client normalizes `tool_call.id` or drops older `reasoning_content`.
- **First-class `prime-agent` wire compatibility:** Emits `delta.reasoning_content`, `delta.content`, `delta.tool_calls`, `finish_reason`, and `usage.prompt_tokens_details.cached_tokens` (exact TITO prefix tokens reused). Translates Tinker context-window overflow errors into OpenAI-shaped HTTP 400 `"prompt is too long"` without mutating segment state so `prime-agent` triggers compaction cleanly.
- **Root vs. Subagent vs. Compaction separation:** Concurrent Depth-1 RLM subagents sample in parallel outside the per-rollout lock and land in separate `role="subagent"` segments; `rollout_to_data(..., include_subagents=False)` trains strictly on Root + post-compaction segments by default.
- **RL-ready `Datum` export & turn-level credit:** Supports per-turn advantages (`turn_advantages`), automatic unknown-tool detection (`unknown_tool_turn_indices` + `unknown_tool_turn_penalty`), `prepare_datum_for_loss(..., "gspo" | "cispo")`, hot-swapping weights (`set_sampling_client`), and JSONL trace export/reload.

## Quickstart

```bash
uv sync
uv run pytest -v
```

### Embedded in a Tinker RL / SDFT training loop

```python
from tml_renderers.renderers import Inkling2
from tinker_tito_proxy import TITOProxyServer, rollout_to_data

async with TITOProxyServer(
    renderer=Inkling2(),
    sampling_client=sampling_client,
    model_label="thinkingmachines/Inkling-2-Mini",
) as proxy:
    # Generate a ready-to-use prime-agent models.json pointed at this rollout
    models_json = proxy.build_prime_models_json("rollout-001", iter=1)

    # ... run unmodified `prime-agent` (locally or in Modal via tunnel) ...

    result = proxy.finalize_rollout("rollout-001")
    print(result.telemetry.to_dict())
    # -> tito_continuation_hit_rate=1.0, effective_kv_reuse_ratio=0.85+

    datums = rollout_to_data(
        result,
        advantage=+1.0,
        include_subagents=False,
        turn_advantages={0: -0.5, 1: +1.0},  # optional turn-level RULER credit
        loss_fn="cispo",
    )

    # Between RL steps, hot-swap updated sampler weights with zero server restart:
    proxy.set_sampling_client(next_sampling_client)
```

### Standalone CLI server

```bash
export TINKER_API_KEY=...
uv run tinker-tito-proxy serve \
  --base-model thinkingmachines/Inkling-2-Mini \
  --port 7462 \
  --export-jsonl runs/traces.jsonl
```

Control endpoints when running standalone:
- `GET /healthz` — liveness + global TITO continuation hit rate
- `GET /v1/models` — configured model metadata
- `POST /r/rollout_id/<id>/v1/chat/completions` — OpenAI chat completions (streaming & non-streaming)
- `GET /tito/rollouts/<id>/summary` — live `RolloutTelemetry`
- `POST /tito/rollouts/<id>/finalize` — pop rollout, append to `--export-jsonl` if set, and return full segments + turns
- `DELETE /tito/rollouts/<id>` — discard an aborted rollout
- `POST /tito/model_path` — hot-swap `tinker://...` sampler weights over HTTP between RL steps without restarting the proxy

## Live-verified examples (`prime-agent` + Tinker + Modal Harbor)

1. **Local `prime-agent` (multi-turn REPL + 3 parallel Depth-1 RLM subagents):**
   ```bash
   uv run python examples/prime_agent_smoke.py --base-model thinkingmachines/Inkling-2-Mini --mode both
   ```
   Verified live on `prime-agent 0.10.10` + Tinker `Inkling-2-Mini`: **19 interleaved turns** across 1 Root + 3 concurrent subagents, **`15/15` (`100%`) exact TITO continuation hits**, **`79.2%` KV prefix reuse**, packed into **1 Root `Datum` + 3 Subagent `Datum`s**.

2. **Modal Harbor Sandbox (zero ngrok, zero `TINKER_API_KEY` inside the task sandbox):**
   ```bash
   uv run python examples/harbor_modal_smoke.py --base-model thinkingmachines/Inkling-2-Mini --task-offset 0
   ```
   Spins up an isolated Modal CPU proxy sandbox (`encrypted_ports=[7462]` + ephemeral Bearer token), runs unmodified Linux `prime-agent` inside a Harbor Modal sandbox (`docker.io/ybelkada/termgrade-base:v1`), grades post-rollout via `/tests/test.sh`, and harvests exact `tinker.Datum`s over HTTPS. Verified live on `termgrade::task_00000_3fb526`: **`reward=1`**, **16 turns**, **`15/15` (`100%`) exact TITO hits**, **`96.12%` KV prefix reuse (`431,813 / 449,223` tokens)**, packed into **1 single Root `Datum` (`seq_len=38,826`, `trainable_tokens=21,417`)**.

