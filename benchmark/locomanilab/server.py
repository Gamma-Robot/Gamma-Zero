"""gr00t-compatible ZMQ policy server and CLI for gamma-zero on LocoManiLab."""

from __future__ import annotations

import argparse
import json
import logging
import signal
import time
from pathlib import Path
from typing import Any

import torch

from benchmark.locomanilab.catalog import MODES, ROOT, read, require, resolve_sonic_policy
from benchmark.locomanilab.policy import LocoManiLabPolicy


def serve_batched(
    policy: LocoManiLabPolicy,
    host: str,
    port: int,
    max_batch_size: int,
    max_wait_ms: int,
) -> None:
    import msgpack_numpy as mnp
    import zmq

    ctx = zmq.Context.instance()
    sock = ctx.socket(zmq.ROUTER)
    sock.setsockopt(zmq.LINGER, 500)
    sock.bind(f"tcp://{host}:{port}")
    poller = zmq.Poller()
    poller.register(sock, zmq.POLLIN)
    print(
        f"[gamma-zero] PolicyServer ready on tcp://{host}:{port} "
        f"(batched ROUTER max_batch={max_batch_size} wait={max_wait_ms}ms "
        f"compile={policy.compile_model})",
        flush=True,
    )

    def send_reply(envelope: list[bytes], resp: Any) -> None:
        sock.send_multipart(envelope + [mnp.packb(resp, use_bin_type=True)])

    def handle_non_action(endpoint: str, data: dict[str, Any]) -> tuple[bool, Any]:
        if endpoint == "ping":
            return True, policy.ping()
        if endpoint == "kill":
            return False, {"status": "killing"}
        if endpoint == "reset":
            return True, policy.reset(options=data.get("options"))
        if endpoint == "get_modality_config":
            return True, policy.get_modality_config()
        if endpoint == "end_session":
            return True, policy.end_session(options=data.get("options") or data)
        return True, {"error": f"unknown endpoint {endpoint!r}"}

    running = True
    while running:
        # Let Python dispatch a termination signal even with no clients connected.
        if not sock.poll(250, zmq.POLLIN):
            continue
        frames = sock.recv_multipart()
        envelope, payload = frames[:-1], frames[-1]
        try:
            req = mnp.unpackb(payload, raw=False)
            endpoint = req.get("endpoint", "get_action")
            data = req.get("data") or {}
        except Exception as exc:  # noqa: BLE001
            logging.exception("failed to decode request")
            send_reply(envelope, {"error": f"{type(exc).__name__}: {exc}"})
            continue

        if endpoint != "get_action":
            try:
                running, resp = handle_non_action(endpoint, data)
            except Exception as exc:  # noqa: BLE001
                logging.exception("request failed")
                resp = {"error": f"{type(exc).__name__}: {exc}"}
            send_reply(envelope, resp)
            continue

        batch: list[tuple[list[bytes], dict[str, Any], dict[str, Any] | None]] = [
            (envelope, data.get("observation", {}), data.get("options"))
        ]
        deadline = time.monotonic() + max_wait_ms / 1000.0
        while len(batch) < max_batch_size:
            remaining_ms = int((deadline - time.monotonic()) * 1000.0)
            if remaining_ms <= 0:
                break
            events = dict(poller.poll(remaining_ms))
            if sock not in events:
                break
            follow = sock.recv_multipart()
            env2, pay2 = follow[:-1], follow[-1]
            try:
                req2 = mnp.unpackb(pay2, raw=False)
                ep2 = req2.get("endpoint", "get_action")
                d2 = req2.get("data") or {}
            except Exception as exc:  # noqa: BLE001
                logging.exception("failed to decode queued request")
                send_reply(env2, {"error": f"{type(exc).__name__}: {exc}"})
                continue
            if ep2 != "get_action":
                try:
                    keep, resp2 = handle_non_action(ep2, d2)
                    if not keep:
                        running = False
                except Exception as exc:  # noqa: BLE001
                    logging.exception("queued non-action request failed")
                    resp2 = {"error": f"{type(exc).__name__}: {exc}"}
                send_reply(env2, resp2)
            else:
                batch.append((env2, d2.get("observation", {}), d2.get("options")))

        try:
            results = policy.get_actions_batch([(obs, opts) for _, obs, opts in batch])
            for (env_i, _, _), resp_i in zip(batch, results, strict=True):
                send_reply(env_i, resp_i)
        except Exception as exc:  # noqa: BLE001
            logging.exception("batched get_action failed")
            error = {"error": f"{type(exc).__name__}: {exc}"}
            for env_i, _, _ in batch:
                send_reply(env_i, error)
    print("[gamma-zero] server stopped", flush=True)


def serve(policy: LocoManiLabPolicy, host: str, port: int) -> None:
    import msgpack_numpy as mnp
    import zmq

    sock = zmq.Context.instance().socket(zmq.REP)
    sock.setsockopt(zmq.LINGER, 500)
    sock.bind(f"tcp://{host}:{port}")
    print(f"[gamma-zero] PolicyServer ready on tcp://{host}:{port}", flush=True)
    running = True
    while running:
        if not sock.poll(250, zmq.POLLIN):
            continue
        try:
            req = mnp.unpackb(sock.recv(), raw=False)
            endpoint = req.get("endpoint", "get_action")
            data = req.get("data") or {}
            if endpoint == "ping":
                resp = policy.ping()
            elif endpoint == "kill":
                running, resp = False, {"status": "killing"}
            elif endpoint == "reset":
                resp = policy.reset(options=data.get("options"))
            elif endpoint == "get_modality_config":
                resp = policy.get_modality_config()
            elif endpoint == "end_session":
                resp = policy.end_session(options=data.get("options") or data)
            elif endpoint == "get_action":
                resp = policy.get_action(data.get("observation", {}), data.get("options"))
            else:
                resp = {"error": f"unknown endpoint {endpoint!r}"}
        except Exception as exc:  # noqa: BLE001
            logging.exception("request failed")
            resp = {"error": f"{type(exc).__name__}: {exc}"}
        sock.send(mnp.packb(resp, use_bin_type=True))
    print("[gamma-zero] server stopped", flush=True)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--mode", required=True, choices=MODES)
    parser.add_argument(
        "--checkpoint", type=Path, default=None, help="optional model.safetensors override"
    )
    parser.add_argument("--sonic-policy", type=Path, default=None, help="SONIC v1.1 policy.yaml")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=5550)
    parser.add_argument("--steps", type=int, default=10, help="flow-matching steps")
    parser.add_argument("--seed", type=int, default=20261013)
    parser.add_argument("--initial-prompt", default=None)
    parser.add_argument("--cpu-threads", type=int, default=4)
    parser.add_argument(
        "--no-verify", action="store_true", help="skip SHA-256 checks of the release files"
    )
    parser.add_argument(
        "--compile", action="store_true", help="compile model.velocities with torch.compile"
    )
    parser.add_argument(
        "--max-batch-size",
        type=int,
        default=1,
        help="dynamic batch size (>1 uses ZMQ ROUTER batching)",
    )
    parser.add_argument(
        "--max-wait-ms",
        type=int,
        default=30,
        help="max ms to coalesce concurrent get_action calls",
    )
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="run a fixed-input smoke test and print a JSON summary without serving",
    )
    parser.add_argument("--require-exact", action="store_true")
    args = parser.parse_args(argv)

    torch.set_num_threads(args.cpu_threads)
    logging.basicConfig(level=logging.INFO, format="[gamma-zero] %(message)s")
    t0 = time.monotonic()
    policy = LocoManiLabPolicy(
        args.mode,
        checkpoint=args.checkpoint,
        sonic_policy=None if args.smoke else resolve_sonic_policy(args.sonic_policy),
        steps=args.steps,
        seed=args.seed,
        initial_prompt=args.initial_prompt,
        verify=not args.no_verify,
        compile_model=args.compile,
        max_batch_size=args.max_batch_size,
    )
    if args.smoke:
        summary = policy.smoke_test()
        expected = read(ROOT / "examples/locomanilab/expected.json")[args.mode]
        matches = all(summary.get(k) == v for k, v in expected.items())
        summary["exact_h100_match"] = matches
        if args.require_exact:
            require(matches, f"Output differs from the H100 reference for {args.mode}")
        print(json.dumps(summary, allow_nan=False), flush=True)
        return 0

    policy.warmup()
    print(
        json.dumps(
            {
                "event": "gamma_zero_loaded",
                "mode": args.mode,
                "checkpoint": str(policy.checkpoint),
                "device": str(policy.device),
                "steps": args.steps,
                "seed": args.seed,
                "compile": args.compile,
                "max_batch_size": args.max_batch_size,
                "load_s": round(time.monotonic() - t0, 1),
            }
        ),
        flush=True,
    )

    def stop(*_: Any) -> None:
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, stop)
    try:
        if args.max_batch_size > 1:
            serve_batched(policy, args.host, args.port, args.max_batch_size, args.max_wait_ms)
        else:
            serve(policy, args.host, args.port)
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
