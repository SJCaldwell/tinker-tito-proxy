"""Command-line entry point for running `tinker-tito-proxy` as a standalone server."""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import importlib
import logging
import os
import signal
import sys
from typing import Any

import tinker
import tml_renderers
from tml_renderers.renderer import Renderer
from tml_renderers.renderers import Inkling2

from tinker_tito_proxy.server import TITOProxyServer


def load_renderer(
    model_name: str,
    *,
    renderer_spec: str | None = None,
    effort: float | None = None,
) -> Renderer:
    """Resolve a `tml_renderers.Renderer` from model name or explicit spec."""
    if renderer_spec is None:
        if "inkling-2" in model_name.lower() or "inkling2" in model_name.lower():
            return Inkling2(effort=effort)
        return tml_renderers.get_default_renderer(model_name)

    lower = renderer_spec.strip().lower()
    if lower in ("inkling2", "inkling-2"):
        return Inkling2(effort=effort)

    if ":" in renderer_spec:
        mod_name, attr_path = renderer_spec.split(":", 1)
        obj: Any = importlib.import_module(mod_name)
        for part in attr_path.split("."):
            obj = getattr(obj, part)
        return obj() if callable(obj) else obj

    raise ValueError(
        f"Unsupported --renderer spec {renderer_spec!r}. Use 'inkling2', omit for default, "
        "or pass 'module.path:CallableOrInstance'."
    )


async def _serve_async(args: argparse.Namespace) -> None:
    is_loopback = args.host in ("127.0.0.1", "localhost", "::1")
    auth_token = args.auth_token or os.environ.get("TINKER_PROXY_AUTH_TOKEN")
    if not is_loopback and not auth_token:
        raise SystemExit(
            "Refusing to bind non-loopback host without --auth-token or TINKER_PROXY_AUTH_TOKEN."
        )

    renderer = load_renderer(args.base_model, renderer_spec=args.renderer, effort=args.effort)
    service_client = tinker.ServiceClient()
    if args.model_path:
        sampling_client = await service_client.create_sampling_client(
            model_path=args.model_path,
            base_model=args.base_model,
        )
    else:
        sampling_client = await service_client.create_sampling_client(base_model=args.base_model)

    async def _swap_sampler(model_path: str | None, base_model: str | None) -> Any:
        target_base = base_model or args.base_model
        if model_path:
            return await service_client.create_sampling_client(
                model_path=model_path,
                base_model=target_base,
            )
        return await service_client.create_sampling_client(base_model=target_base)

    model_label = args.model_label or args.base_model
    server = TITOProxyServer(
        renderer=renderer,
        sampling_client=sampling_client,
        model_label=model_label,
        host=args.host,
        port=args.port,
        auth_token=auth_token,
        default_max_tokens=args.default_max_tokens,
        max_context_tokens=args.max_context_tokens,
        export_jsonl_path=args.export_jsonl,
        sampler_swap_fn=_swap_sampler,
    )

    stop_event = asyncio.Event()
    loop = asyncio.get_running_loop()
    for sig in (signal.SIGINT, signal.SIGTERM):
        with contextlib.suppress(NotImplementedError):
            loop.add_signal_handler(sig, stop_event.set)

    async with server:
        print(
            f"tinker-tito-proxy listening on http://{args.host}:{server.port} "
            f"(model={model_label}, renderer={type(renderer).__name__})",
            flush=True,
        )
        print(
            f"Rollout endpoint example: {server.rollout_base_url('rollout-001')}/chat/completions",
            flush=True,
        )
        await stop_event.wait()


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="tinker-tito-proxy",
        description="Stateful conversation-tree TITO OpenAI proxy for Tinker.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    serve = sub.add_parser("serve", help="Run the HTTP proxy server.")
    serve.add_argument(
        "--base-model",
        required=True,
        help="Base model name (e.g. thinkingmachines/Inkling-2-Mini or Qwen/Qwen3-8B).",
    )
    serve.add_argument(
        "--model-path",
        default=None,
        help="Optional Tinker sampler weights URI (tinker://...).",
    )
    serve.add_argument(
        "--model-label",
        default=None,
        help="Model ID reported in OpenAI responses and /v1/models (defaults to --base-model).",
    )
    serve.add_argument(
        "--renderer",
        default=None,
        help="Optional renderer override ('inkling2' or 'module:attr').",
    )
    serve.add_argument(
        "--effort",
        type=float,
        default=None,
        help="Optional Inkling2 reasoning effort value.",
    )
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=7462)
    serve.add_argument("--auth-token", default=None)
    serve.add_argument("--default-max-tokens", type=int, default=4096)
    serve.add_argument(
        "--max-context-tokens",
        type=int,
        default=None,
        help="Optional proxy-enforced prompt token ceiling to trigger harness overflow compaction.",
    )
    serve.add_argument(
        "--export-jsonl",
        default=None,
        help="Optional JSONL path where finalized rollouts are appended automatically.",
    )
    serve.add_argument("--log-level", default="INFO")

    args = parser.parse_args(argv)
    logging.basicConfig(
        level=getattr(logging, args.log_level.upper(), logging.INFO),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )

    if args.command == "serve":
        asyncio.run(_serve_async(args))
    else:
        sys.exit(2)


if __name__ == "__main__":
    main()
