"""Live end-to-end smoke test: unmodified `prime-agent` -> `tinker-tito-proxy` -> real Tinker.

Usage:
    source ~/.zshrc
    uv run python examples/prime_agent_smoke.py \
        --base-model thinkingmachines/Inkling-2-Mini \
        --mode both
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import tempfile
from pathlib import Path
from typing import Any

import tinker

from tinker_tito_proxy import TITOProxyServer, export_rollout_jsonl, rollout_to_data
from tinker_tito_proxy.cli import load_renderer


def _print_rollout_report(name: str, result: Any, *, final_stdout: str) -> None:
    print(f"\n{'=' * 72}")
    print(f"LIVE ROLLOUT REPORT: {name} (rollout_id={result.rollout_id})")
    print(f"{'=' * 72}")
    print("Telemetry:", json.dumps(result.telemetry.to_dict(), indent=2))
    print("\nPer-turn breakdown:")
    print(
        f"{'branch':<14} {'role':<10} {'t':>2} {'hit':>5} {'mode':<20} "
        f"{'reused':>7} {'delta':>6} {'comp':>5} {'fin':<10} {'miss_reason'}"
    )
    for tr in result.turns:
        print(
            f"{tr.branch_id:<14} {tr.role:<10} {tr.turn_index:>2} "
            f"{tr.tito_hit!s:>5} {tr.tito_match_mode:<20} "
            f"{tr.prefix_tokens_reused:>7} {tr.delta_prompt_tokens:>6} "
            f"{tr.completion_tokens:>5} {tr.finish_reason:<10} {tr.tito_miss_reason or '-'}"
        )
    datums_root = rollout_to_data(result, advantage=1.0, include_subagents=False)
    datums_all = rollout_to_data(result, advantage=1.0, include_subagents=True)
    print(
        f"\nSegments: {len(result.segments)} | Root Datums: {len(datums_root)} | All Datums: {len(datums_all)}"
    )
    for idx, d in enumerate(datums_all):
        n_tok = len(d.loss_fn_inputs["target_tokens"].data)
        n_train = sum(1 for m in d.loss_fn_inputs["mask"].data if m > 0.0)
        print(f"  Datum[{idx}]: seq_len={n_tok}, trainable_tokens={n_train}")

    # Extract final answer snippet from prime-agent JSON events
    last_text = ""
    for line in final_stdout.splitlines():
        s = line.strip()
        if not s.startswith("{"):
            continue
        try:
            ev = json.loads(s)
        except json.JSONDecodeError:
            continue
        if ev.get("type") == "turn_end" and isinstance(ev.get("message"), dict):
            content = ev["message"].get("content")
            if isinstance(content, list):
                txt = "\n".join(
                    str(b.get("text", ""))
                    for b in content
                    if isinstance(b, dict) and b.get("type") == "text"
                ).strip()
                if txt:
                    last_text = txt
            elif isinstance(content, str) and content.strip():
                last_text = content.strip()
    if last_text:
        print(f"\nFinal assistant reply:\n{last_text[:600]}")


async def _run_one_prime_rollout(
    proxy: TITOProxyServer,
    *,
    rollout_id: str,
    model_id: str,
    prime_bin: str,
    prompt: str,
    files: dict[str, str] | None = None,
    context_window: int = 65536,
    max_tokens: int = 4096,
    settings_json: dict[str, Any] | None = None,
    timeout_s: int = 180,
) -> tuple[int, str, str, Any]:
    with tempfile.TemporaryDirectory(prefix=f"tito_prime_{rollout_id}_") as tmpdir:
        agent_dir = Path(tmpdir) / "agent_dir"
        work_dir = Path(tmpdir) / "workspace"
        agent_dir.mkdir(parents=True)
        work_dir.mkdir(parents=True)

        for rel, content in (files or {}).items():
            fpath = work_dir / rel
            fpath.parent.mkdir(parents=True, exist_ok=True)
            fpath.write_text(content, encoding="utf-8")

        models_json = proxy.build_prime_models_json(
            rollout_id,
            provider_name="tinker-tito",
            context_window=context_window,
            max_tokens=max_tokens,
        )
        (agent_dir / "models.json").write_text(models_json, encoding="utf-8")
        if settings_json is not None:
            (agent_dir / "settings.json").write_text(
                json.dumps(settings_json, indent=2), encoding="utf-8"
            )

        env = os.environ.copy()
        env["PRIME_AGENT_CODING_AGENT_DIR"] = str(agent_dir)
        env["PRIME_AGENT_TELEMETRY"] = "0"
        env["DO_NOT_TRACK"] = "1"

        cmd = [
            prime_bin,
            "-p",
            "--mode",
            "json",
            "--no-session",
            "--no-skills",
            "--no-context-files",
            "--no-prompt-templates",
            "--no-themes",
            "--cwd",
            str(work_dir),
            "--provider",
            "tinker-tito",
            "--model",
            model_id,
            "--",
            prompt,
        ]
        proc = await asyncio.create_subprocess_exec(
            *cmd,
            cwd=str(work_dir),
            env=env,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        try:
            stdout_b, stderr_b = await asyncio.wait_for(proc.communicate(), timeout=timeout_s)
        except TimeoutError:
            proc.kill()
            stdout_b, stderr_b = await proc.communicate()
            return (
                -1,
                stdout_b.decode(errors="replace"),
                f"TIMEOUT after {timeout_s}s\n" + stderr_b.decode(errors="replace"),
                proxy.finalize_rollout(rollout_id),
            )

        result = proxy.finalize_rollout(rollout_id)
        return (
            int(proc.returncode or 0),
            stdout_b.decode(errors="replace"),
            stderr_b.decode(errors="replace"),
            result,
        )


async def run_smoke(args: argparse.Namespace) -> None:
    renderer = load_renderer(args.base_model, renderer_spec=args.renderer, effort=args.effort)
    service = tinker.ServiceClient()
    if args.model_path:
        sampling_client = await service.create_sampling_client(
            model_path=args.model_path,
            base_model=args.base_model,
        )
    else:
        sampling_client = await service.create_sampling_client(base_model=args.base_model)

    results = []
    async with TITOProxyServer(
        renderer=renderer,
        sampling_client=sampling_client,
        model_label=args.base_model,
    ) as proxy:
        if args.mode in ("single", "both"):
            rc, out, err, res = await _run_one_prime_rollout(
                proxy,
                rollout_id="live-multiturn-01",
                model_id=args.base_model,
                prime_bin=args.prime_bin,
                prompt=(
                    "There is a file `numbers.txt` in the current directory. "
                    "Step 1: Use `python_repl` to inspect `numbers.txt` and compute the sum of all integers in it. "
                    "Step 2: In a SECOND `python_repl` call, write that integer sum into `result.txt` and read `result.txt` back to verify it. "
                    "Finally reply with `ANSWER: <sum>`."
                ),
                files={"numbers.txt": "17\n23\n104\n56\n"},
            )
            print(f"[single] rc={rc} stderr_tail={err.strip()[-300:]!r}")
            _print_rollout_report("Multi-Turn Local REPL", res, final_stdout=out)
            results.append(res)

        if args.mode in ("subagent", "both"):
            docs = {
                "docs/alpha.txt": "Project Alpha report: Owner is Elena Rostova. Quarterly spend was $14,200. Status: ON_TRACK. Note: Bob reviewed earlier draft.",
                "docs/beta.txt": "Project Beta report: Owner is Marcus Vance. Quarterly spend was $28,500. Status: AT_RISK due to vendor delay.",
                "docs/gamma.txt": "Project Gamma report: Owner is Priya Nair. Quarterly spend was $9,800. Status: COMPLETE ahead of schedule.",
            }
            rc, out, err, res = await _run_one_prime_rollout(
                proxy,
                rollout_id="live-subagent-01",
                model_id=args.base_model,
                prime_bin=args.prime_bin,
                prompt=(
                    "There are 3 project reports in `docs/alpha.txt`, `docs/beta.txt`, and `docs/gamma.txt`. "
                    "You MUST use `python_repl` to spawn 3 parallel RLM child subagents (one per file) using `rlm.spawn` or `rlm.spawn_many` "
                    "and `await rlm.end_turn()` (do NOT sleep-poll) so each subagent extracts the project's Owner, Spend, and Status. "
                    "After all 3 subagents report back, compute the total spend across all 3 projects in Python and reply with "
                    "`ANSWER: <total_spend> | <at_risk_owner>`."
                ),
                files=docs,
                timeout_s=240,
            )
            print(f"[subagent] rc={rc} stderr_tail={err.strip()[-300:]!r}")
            _print_rollout_report("Parallel RLM Subagents", res, final_stdout=out)
            results.append(res)

        if args.mode in ("compaction", "all"):
            chunk_lines = [
                f"RECORD_{i:04d} | dept=finance | region=emea | status=ok | notes=routine_audit_entry_{i}_verified"
                for i in range(180)
            ]
            chunk_lines[142] = (
                "RECORD_0142 | dept=finance | region=emea | status=SPECIAL | secret_code=ZEBRA-9182"
            )
            # Enforce a 17,500 prompt-token ceiling on the proxy so printing audit_log.txt (~5.4K
            # tokens on top of the ~13.1K system prompt -> ~18.6K) triggers real mid-task overflow
            # compaction in prime-agent, followed by post-compaction continuation turns!
            prev_cap = proxy.engine.max_context_tokens
            proxy.engine.max_context_tokens = 17500
            try:
                rc, out, err, res = await _run_one_prime_rollout(
                    proxy,
                    rollout_id="live-compaction-01",
                    model_id=args.base_model,
                    prime_bin=args.prime_bin,
                    prompt=(
                        "There are two files: `audit_log.txt` and `multiplier.txt`. "
                        "You MUST complete these steps in order across separate `python_repl` calls:\n"
                        "Step 1: Print the ENTIRE contents of `audit_log.txt` verbatim.\n"
                        "Step 2: In a new `python_repl` call, read `multiplier.txt` and compute `code * multiplier` where `code` is the number in `ZEBRA-<num>` from the SPECIAL record.\n"
                        "Step 3: In a third `python_repl` call, write that integer product to `product.txt` and read `product.txt` back to verify.\n"
                        "Step 4: Reply with `ANSWER: <product>`."
                    ),
                    files={
                        "audit_log.txt": "\n".join(chunk_lines) + "\n",
                        "multiplier.txt": "3\n",
                    },
                    context_window=65536,
                    max_tokens=4096,
                    settings_json={
                        "compaction": {
                            "enabled": True,
                            "keepRecentTokens": 300,
                        }
                    },
                    timeout_s=240,
                )
            finally:
                proxy.engine.max_context_tokens = prev_cap
            print(f"[compaction] rc={rc} stderr_tail={err.strip()[-300:]!r}")
            _print_rollout_report("Live Overflow Mid-Task Compaction", res, final_stdout=out)
            results.append(res)

    if args.out_jsonl and results:
        export_rollout_jsonl(results, args.out_jsonl, append=False)
        print(f"\nSaved {len(results)} live trace(s) to {args.out_jsonl}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-model", default="thinkingmachines/Inkling-2-Mini")
    parser.add_argument("--model-path", default=None)
    parser.add_argument("--renderer", default=None)
    parser.add_argument("--effort", type=float, default=None)
    parser.add_argument("--prime-bin", default=str(Path.home() / ".local" / "bin" / "prime-agent"))
    parser.add_argument(
        "--mode", choices=("single", "subagent", "compaction", "both", "all"), default="both"
    )
    parser.add_argument("--out-jsonl", default=None)
    args = parser.parse_args()
    asyncio.run(run_smoke(args))


if __name__ == "__main__":
    main()
