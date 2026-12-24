"""Live end-to-end Harbor task on Modal Sandbox -> isolated Modal tinker-tito-proxy -> real Tinker.

Architecture (zero ngrok, zero TINKER_API_KEY inside the untrusted Harbor sandbox):
1. Proxy Sandbox (Modal CPU, `encrypted_ports=[7462]`, ephemeral Bearer token, holds TINKER_API_KEY):
   runs `tinker-tito-proxy serve --base-model ... --host 0.0.0.0 --port 7462`.
2. Harbor Task Sandbox (Modal, official Harbor Docker image + cached `prime-agent-linux-bin` volume):
   runs `setup.sh`, points unmodified Linux `prime-agent` at `https://<proxy-tunnel>/r/rollout_id/<id>/v1`.
3. Leak-proof Harbor Verifier: uploads `/tests/*` ONLY after `prime-agent` finishes, runs
   `bash /tests/test.sh`, and reads `/logs/verifier/reward.txt`.
4. Harvests exact `RolloutResult` via `POST /tito/rollouts/<id>/finalize` and builds `tinker.Datum`s.

Usage:
    source ~/.zshrc
    uv run python examples/harbor_modal_smoke.py --task-offset 0
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import io
import json
import os
import secrets
import tarfile
import time
from pathlib import Path
from typing import Any

import aiohttp
import modal
from huggingface_hub import HfApi, hf_hub_download

from tinker_tito_proxy import RolloutResult, export_rollout_jsonl, rollout_to_data

TERMGRADE_REPO = "harness-hub/termgrade-train-harbor"
TERMGRADE_IMAGE = "docker.io/ybelkada/termgrade-base:v1"
PRIME_BIN_VOLUME_NAME = "prime-agent-linux-bin"
PRIME_VOL_MOUNT = "/opt/prime-agent-vol"
REPO_ROOT = Path(__file__).resolve().parents[1]


def _setup_requires_network(setup_script: str) -> bool:
    low = setup_script.lower()
    markers = ("apt-get ", "apt install", "pip install", "curl ", "wget ", "git clone http")
    return any(m in low for m in markers)


def load_one_termgrade_task(offset: int = 0, task_name: str | None = None) -> dict[str, Any]:
    """Load one offline Harbor task from `harness-hub/termgrade-train-harbor`."""
    api = HfApi()
    all_files = api.list_repo_files(TERMGRADE_REPO, repo_type="dataset")
    discovered = sorted(
        {f.split("/")[1] for f in all_files if f.startswith("tasks/") and len(f.split("/")) > 2}
    )
    candidates = [task_name] if task_name else discovered[offset:]

    for name in candidates:
        setup_path = hf_hub_download(
            TERMGRADE_REPO, filename=f"tasks/{name}/environment/setup.sh", repo_type="dataset"
        )
        setup_script = Path(setup_path).read_text(encoding="utf-8")
        if task_name is None and _setup_requires_network(setup_script):
            continue
        instr_path = hf_hub_download(
            TERMGRADE_REPO, filename=f"tasks/{name}/instruction.md", repo_type="dataset"
        )
        instruction = Path(instr_path).read_text(encoding="utf-8")
        tests_prefix = f"tasks/{name}/tests/"
        tests_files: dict[str, bytes] = {}
        for f in all_files:
            if not f.startswith(tests_prefix):
                continue
            rel = f[len(tests_prefix) :]
            if not rel or rel.endswith("/"):
                continue
            tests_files[rel] = Path(
                hf_hub_download(TERMGRADE_REPO, filename=f, repo_type="dataset")
            ).read_bytes()
        return {
            "task_name": name,
            "docker_image": TERMGRADE_IMAGE,
            "setup_script": setup_script,
            "instruction": instruction,
            "tests_files": tests_files,
        }
    raise RuntimeError(f"Could not find an offline TermGrade task starting at offset={offset}")


def _tar_bytes_map(files: dict[str, bytes]) -> bytes:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tf:
        for rel, content in sorted(files.items()):
            info = tarfile.TarInfo(name=rel)
            info.size = len(content)
            tf.addfile(info, io.BytesIO(content))
    return buf.getvalue()


async def _exec_capture(sb: Any, cmd: str, *, timeout_s: int = 180) -> tuple[int, str, str]:
    proc = await sb.exec.aio("bash", "-lc", cmd, timeout=timeout_s)
    out_task = asyncio.create_task(proc.stdout.read.aio())
    err_task = asyncio.create_task(proc.stderr.read.aio())
    rc = await proc.wait.aio()
    out, err = await asyncio.gather(out_task, err_task)
    return int(rc or 0), str(out), str(err)


def _build_models_json(*, base_url: str, auth_token: str, model_id: str) -> str:
    return json.dumps(
        {
            "providers": {
                "tinker-tito": {
                    "api": "openai-completions",
                    "baseUrl": base_url,
                    "apiKey": auth_token,
                    "models": [
                        {
                            "id": model_id,
                            "name": model_id,
                            "api": "openai-completions",
                            "reasoning": True,
                            "contextWindow": 65536,
                            "maxTokens": 4096,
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
        },
        indent=2,
    )


async def _wait_healthz(proxy_origin: str, timeout_s: float = 120.0) -> dict[str, Any]:
    deadline = time.monotonic() + timeout_s
    last_err = ""
    async with aiohttp.ClientSession() as http:
        while time.monotonic() < deadline:
            try:
                async with http.get(
                    f"{proxy_origin}/healthz", timeout=aiohttp.ClientTimeout(total=5)
                ) as resp:
                    if resp.status == 200:
                        return await resp.json()
                    last_err = f"HTTP {resp.status}"
            except Exception as exc:
                last_err = str(exc)
            await asyncio.sleep(1.5)
    raise RuntimeError(f"Proxy at {proxy_origin}/healthz not ready after {timeout_s}s: {last_err}")


async def run_harbor_smoke(args: argparse.Namespace) -> None:
    tinker_api_key = os.environ.get("TINKER_API_KEY")
    if not tinker_api_key:
        raise SystemExit("TINKER_API_KEY must be set in the environment.")

    task = load_one_termgrade_task(offset=args.task_offset, task_name=args.task_name)
    task_name = task["task_name"]
    rollout_id = f"harbor-{task_name}"
    auth_token = secrets.token_urlsafe(24)

    print(f"[harbor] Loaded task: termgrade::{task_name}", flush=True)
    print(
        f"[harbor] Instruction preview: {task['instruction'][:220].replace(chr(10), ' ')}...",
        flush=True,
    )

    app = await modal.App.lookup.aio("tinker-tito-proxy-harbor-smoke", create_if_missing=True)
    vol = modal.Volume.from_name(PRIME_BIN_VOLUME_NAME)

    proxy_image = (
        modal.Image.debian_slim(python_version="3.12")
        .pip_install(
            "aiohttp>=3.9.0",
            "tinker>=0.39.0",
            "tml-renderers>=0.5.0",
            "torch>=2.10.0",
        )
        .add_local_dir(
            str(REPO_ROOT / "src" / "tinker_tito_proxy"),
            remote_path="/app/tinker_tito_proxy",
        )
    )

    proxy_cmd = (
        "PYTHONPATH=/app python -m tinker_tito_proxy.cli serve "
        f"--base-model {args.base_model} "
        f"--host 0.0.0.0 --port 7462 --auth-token {auth_token}"
    )
    if args.model_path:
        proxy_cmd += f" --model-path {args.model_path}"

    print("[modal] Starting isolated tinker-tito-proxy Modal sandbox...", flush=True)
    proxy_sb = await modal.Sandbox.create.aio(
        "bash",
        "-lc",
        proxy_cmd,
        app=app,
        image=proxy_image,
        encrypted_ports=[7462],
        secrets=[modal.Secret.from_dict({"TINKER_API_KEY": tinker_api_key})],
        cpu=2.0,
        memory=4096,
        timeout=600,
    )
    task_sb: Any = None

    try:
        tunnels = await proxy_sb.tunnels.aio(timeout=60)
        proxy_origin = tunnels[7462].url.rstrip("/")
        print(f"[modal] Proxy HTTPS tunnel: {proxy_origin}", flush=True)

        health = await _wait_healthz(proxy_origin, timeout_s=180.0)
        print(f"[modal] Proxy healthy: {health}", flush=True)

        # Launch the Harbor task sandbox (NO TINKER_API_KEY inside!)
        print(f"[modal] Starting Harbor sandbox ({task['docker_image']})...", flush=True)
        task_image = modal.Image.from_registry(task["docker_image"])
        task_sb = await modal.Sandbox.create.aio(
            app=app,
            image=task_image,
            volumes={PRIME_VOL_MOUNT: vol},
            cpu=2.0,
            memory=2048,
            timeout=600,
        )

        # Preflight: restore cached prime-agent kernel, run setup.sh, write models.json + prompt (NO /tests!)
        rollout_base_url = f"{proxy_origin}/r/rollout_id/{rollout_id}/v1"
        models_json = _build_models_json(
            base_url=rollout_base_url,
            auth_token=auth_token,
            model_id=args.base_model,
        )
        models_b64 = base64.b64encode(models_json.encode()).decode("ascii")
        setup_b64 = base64.b64encode(task["setup_script"].encode()).decode("ascii")
        prompt_b64 = base64.b64encode(task["instruction"].encode()).decode("ascii")

        prep_cmd = f"""
set -euo pipefail
if ! command -v python3 >/dev/null 2>&1 || [ ! -f /etc/ssl/certs/ca-certificates.crt ]; then
  apt-get update -qq
  DEBIAN_FRONTEND=noninteractive apt-get install -y -qq python3 ca-certificates >/dev/null
fi
if [ -f {PRIME_VOL_MOUNT}/prime_kernel_venv.tar.gz ]; then
  tar -xzf {PRIME_VOL_MOUNT}/prime_kernel_venv.tar.gz -C /
fi
mkdir -p /root/.prime/agent /tmp/harbor_io
echo '{models_b64}' | base64 -d > /root/.prime/agent/models.json
echo '{setup_b64}' | base64 -d > /tmp/harbor_io/setup.sh
echo '{prompt_b64}' | base64 -d > /tmp/harbor_io/prompt.txt
bash /tmp/harbor_io/setup.sh
"""
        rc, out, err = await _exec_capture(task_sb, prep_cmd, timeout_s=180)
        if rc != 0:
            raise RuntimeError(
                f"Harbor preflight/setup failed (rc={rc}):\nSTDOUT:{out[-500:]}\nSTDERR:{err[-500:]}"
            )
        print(
            "[modal] Harbor preflight + setup.sh complete. Launching unmodified Linux prime-agent...",
            flush=True,
        )

        t0 = time.monotonic()
        agent_cmd = f"""
export HOME=/root
export PRIME_AGENT_CODING_AGENT_DIR=/root/.prime/agent
export PRIME_AGENT_TELEMETRY=0
export DO_NOT_TRACK=1
export PATH="{PRIME_VOL_MOUNT}/bin:/root/.local/bin:/usr/local/bin:/usr/bin:/bin:$PATH"
PROMPT="$(cat /tmp/harbor_io/prompt.txt)"
timeout -k 10 {args.timeout} {PRIME_VOL_MOUNT}/bin/prime-agent \
  -p --mode json --no-session --no-skills --no-context-files --no-prompt-templates --no-themes \
  --cwd / \
  --provider tinker-tito \
  --model {args.base_model} \
  -- "$PROMPT"
"""
        agent_rc, _agent_out, agent_err = await _exec_capture(
            task_sb, agent_cmd, timeout_s=args.timeout + 30
        )
        wall_s = round(time.monotonic() - t0, 1)
        print(f"[modal] prime-agent finished in {wall_s}s (rc={agent_rc})", flush=True)
        if agent_err.strip():
            print(f"[modal] prime-agent stderr tail: {agent_err.strip()[-300:]}", flush=True)

        # Leak-proof Harbor verification: upload /tests ONLY post-rollout!
        tests_tar_b64 = base64.b64encode(_tar_bytes_map(task["tests_files"])).decode("ascii")
        verify_cmd = f"""
set -u
mkdir -p /tests /logs/verifier
echo '{tests_tar_b64}' | base64 -d | tar -xzf - -C /tests
chmod +x /tests/test.sh
bash /tests/test.sh
echo '===REWARD_START==='
cat /logs/verifier/reward.txt 2>/dev/null || echo 'MISSING'
echo '===REWARD_END==='
"""
        v_rc, v_out, _v_err = await _exec_capture(task_sb, verify_cmd, timeout_s=180)
        reward_str = "MISSING"
        if "===REWARD_START===" in v_out and "===REWARD_END===" in v_out:
            reward_str = (
                v_out.split("===REWARD_START===", 1)[1].split("===REWARD_END===", 1)[0].strip()
            )
        print(f"[harbor] Verifier rc={v_rc}, reward.txt={reward_str!r}", flush=True)

        # Harvest exact TITO RolloutResult from the proxy over HTTPS!
        async with (
            aiohttp.ClientSession() as http,
            http.post(
                f"{proxy_origin}/tito/rollouts/{rollout_id}/finalize",
                headers={"Authorization": f"Bearer {auth_token}"},
                timeout=aiohttp.ClientTimeout(total=30),
            ) as resp,
        ):
            assert resp.status == 200, f"Finalize failed ({resp.status}): {await resp.text()}"
            payload = await resp.json()

        result = RolloutResult.from_dict(payload)
        print(f"\n{'=' * 72}")
        print(f"HARBOR MODAL TITO REPORT: termgrade::{task_name} | reward={reward_str}")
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

        datums = rollout_to_data(result, advantage=1.0, include_subagents=False)
        print(f"\nProduced {len(datums)} Root Tinker Datum(s):")
        for idx, d in enumerate(datums):
            n_tok = len(d.loss_fn_inputs["target_tokens"].data)
            n_train = sum(1 for m in d.loss_fn_inputs["mask"].data if m > 0.0)
            print(f"  Datum[{idx}]: seq_len={n_tok}, trainable_tokens={n_train}")

        if args.out_jsonl:
            export_rollout_jsonl(result, args.out_jsonl, append=False)
            print(f"Saved Harbor trace to {args.out_jsonl}")

    finally:
        if task_sb is not None:
            await task_sb.terminate.aio()
        await proxy_sb.terminate.aio()
        print("[modal] Terminated proxy and Harbor sandboxes cleanly.", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-model", default="thinkingmachines/Inkling-2-Mini")
    parser.add_argument("--model-path", default=None)
    parser.add_argument("--task-offset", type=int, default=0)
    parser.add_argument("--task-name", default=None)
    parser.add_argument("--timeout", type=int, default=240)
    parser.add_argument("--out-jsonl", default=None)
    args = parser.parse_args()
    asyncio.run(run_harbor_smoke(args))


if __name__ == "__main__":
    main()
