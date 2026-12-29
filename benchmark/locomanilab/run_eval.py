"""Command line entry points for the gamma-zero LocoManiLab benchmark."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from typing import NoReturn

ROOT = Path(__file__).resolve().parents[2]
for _path in (ROOT / "src", ROOT):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from gamma_zero.artifacts import require
from benchmark.locomanilab.catalog import MODES, SUITES  # noqa: E402

SERVER_SCRIPT = ROOT / "benchmark" / "locomanilab" / "server.py"


def _policy_python() -> str:
    return os.environ.get("GAMMA_ZERO_PYTHON") or sys.executable


def _policy_env() -> dict:
    env = os.environ.copy()
    paths = [str(ROOT / "src"), str(ROOT)]
    pydeps = env.get("GAMMA_ZERO_PYDEPS")
    if pydeps:
        paths.append(pydeps)
    env["PYTHONPATH"] = os.pathsep.join(dict.fromkeys(paths))
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["PYTHONUNBUFFERED"] = "1"
    return env


# --------------------------------------------------------------------------- #
# Parser
# --------------------------------------------------------------------------- #
def _add_eval_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--suite",
        default=None,
        help="'all' (default) or comma-separated: " + ", ".join(SUITES),
    )
    parser.add_argument(
        "--task",
        default=None,
        help="Single task name from benchmark/locomanilab/configs/tasks.json",
    )
    parser.add_argument(
        "--output",
        default=None,
        help="Output directory (default runs/<timestamp>_<mode>)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print the evaluation plan without loading models or running the simulator",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Skip complete tasks and continue in an existing output directory",
    )
    parser.add_argument(
        "--no-video",
        action="store_true",
        help="Disable MP4 rollouts (--render none)",
    )
    parser.add_argument(
        "--episodes",
        type=int,
        default=None,
        help="Override episodes per task",
    )
    parser.add_argument(
        "--max-steps",
        type=int,
        default=None,
        help="Override maximum steps per episode",
    )
    parser.add_argument(
        "--gpus",
        default=os.getenv("GAMMA_ZERO_GPUS", "0"),
        help="Comma-separated CUDA device IDs for policy servers",
    )
    parser.add_argument(
        "--render-gpus",
        default=os.getenv("LOCOMANILAB_RENDER_GPUS"),
        help="Comma-separated CUDA device IDs for EGL rendering (default: same as --gpus)",
    )
    parser.add_argument("--servers-per-gpu", type=int, default=1)
    parser.add_argument("--workers-per-server", type=int, default=1)
    parser.add_argument(
        "--base-port",
        type=int,
        default=5601,
        help="First TCP port for managed policy servers",
    )
    parser.add_argument(
        "--external-server",
        action="store_true",
        help="Connect to an already running policy server instead of launching one",
    )
    parser.add_argument("--host", default="127.0.0.1", help="Policy server host")
    parser.add_argument(
        "--port",
        type=int,
        default=5550,
        help="Policy server port (used with --external-server)",
    )
    parser.add_argument(
        "--mps",
        action="store_true",
        help="Start isolated per-GPU CUDA MPS daemons for managed policy servers",
    )
    parser.add_argument(
        "--compile",
        action="store_true",
        help="Compile the sampling loop with torch.compile (shared Inductor cache)",
    )
    parser.add_argument(
        "--max-batch-size",
        type=int,
        default=1,
        help="Dynamic batch size per policy server",
    )
    parser.add_argument(
        "--max-wait-ms",
        type=int,
        default=30,
        help="Maximum milliseconds to coalesce concurrent requests into a batch",
    )
    parser.add_argument(
        "--stall-timeout-s",
        type=int,
        default=900,
        help="Kill and retry a sim_client that logs nothing for this many seconds",
    )
    parser.add_argument("--max-retries", type=int, default=3, help="Attempts per task")
    parser.add_argument(
        "--post-retry-rounds",
        type=int,
        default=2,
        help="Extra retry passes for failed tasks while the servers stay warm",
    )
    parser.add_argument(
        "--ort-threads",
        type=int,
        default=0,
        help="SIM2REAL_ORT_NUM_THREADS per sim_client (0 = auto)",
    )
    parser.add_argument(
        "--no-lpt",
        action="store_true",
        help="Disable longest-max-steps-first task ordering",
    )
    parser.add_argument(
        "--no-verify",
        action="store_true",
        help="Skip asset SHA-256 verification inside the policy server",
    )
    parser.add_argument(
        "--locomanilab-root",
        default=os.getenv("LOCOMANILAB_ROOT"),
        help="Official LocoManiLab checkout",
    )
    parser.add_argument(
        "--sim-python",
        default=os.getenv("LOCOMANILAB_SIM_PYTHON"),
        help="Python executable of the LocoManiLab simulator environment",
    )
    parser.add_argument(
        "--sonic-policy",
        default=None,
        help="Override path to the SONIC v1.1 policy.yaml",
    )


def parser() -> argparse.ArgumentParser:
    main = argparse.ArgumentParser(
        prog="./run.sh locomanilab", description="gamma-zero  |  LocoManiLab benchmark"
    )
    sub = main.add_subparsers(dest="command", required=True)

    for mode, desc in zip(
        MODES,
        ("Evaluate the atomic benchmark", "Evaluate the compositional benchmark"),
        strict=True,
    ):
        p = sub.add_parser(mode, help=desc)
        p.set_defaults(mode=mode)
        _add_eval_args(p)

    serve_p = sub.add_parser("serve", help="Start a standalone ZMQ policy server")
    serve_p.add_argument("mode", choices=MODES)
    serve_p.add_argument("--host", default="127.0.0.1")
    serve_p.add_argument("--port", type=int, default=5550)
    serve_p.add_argument("--steps", type=int, default=10)
    serve_p.add_argument("--seed", type=int, default=20261013)
    serve_p.add_argument("--checkpoint", default=None)
    serve_p.add_argument("--sonic-policy", default=None)
    serve_p.add_argument("--initial-prompt", default=None)
    serve_p.add_argument("--cpu-threads", type=int, default=4)
    serve_p.add_argument("--no-verify", action="store_true")
    serve_p.add_argument("--compile", action="store_true")
    serve_p.add_argument("--max-batch-size", type=int, default=1)
    serve_p.add_argument("--max-wait-ms", type=int, default=30)

    smoke_p = sub.add_parser("smoke", help="Fixed-input GPU smoke check without a simulator")
    smoke_p.add_argument("mode", choices=MODES)
    smoke_p.add_argument(
        "--require-exact", action="store_true", help="Require H100 reference hashes"
    )
    smoke_p.add_argument("--policy-gpu", type=int, help="CUDA device index for smoke tests")
    smoke_p.add_argument(
        "--no-verify",
        action="store_true",
        help="Skip SHA-256 verification of model and asset files",
    )

    sum_p = sub.add_parser(
        "summarize", help="Print the official 234-task and domain randomization tables"
    )
    sum_p.add_argument(
        "--run-dir",
        default=None,
        help="Evaluation output directory (default: release archive layout)",
    )
    sum_p.add_argument("--json", action="store_true", help="Print JSON instead of Markdown")

    ver_p = sub.add_parser("verify", help="Offline integrity check of the release archive")
    ver_p.add_argument(
        "--weights",
        action="store_true",
        help="Also hash Safetensors weight files (model, VAE and prompt embeddings)",
    )
    ver_p.add_argument(
        "--videos",
        action="store_true",
        help="Hash indexed videos and require every MP4 on disk to be indexed",
    )
    return main


# --------------------------------------------------------------------------- #
# Subcommands
# --------------------------------------------------------------------------- #
def _exec_server(cmd: list[str], env: dict) -> NoReturn:
    # Keep one PID so a signal sent to the launcher reaches the GPU process.
    if os.sep in cmd[0]:
        cmd[0] = os.path.abspath(cmd[0])
    os.chdir(ROOT)
    os.execvpe(cmd[0], cmd, env)


def smoke(args) -> NoReturn:
    require(SERVER_SCRIPT.is_file(), f"Missing policy server: {SERVER_SCRIPT}")
    cmd = [_policy_python(), "-B", "-u", str(SERVER_SCRIPT), "--mode", args.mode, "--smoke"]
    if args.no_verify:
        cmd.append("--no-verify")
    if args.require_exact:
        cmd.append("--require-exact")
    env = _policy_env()
    if args.policy_gpu is not None:
        require(args.policy_gpu >= 0, "Invalid CUDA index")
        env["CUDA_VISIBLE_DEVICES"] = str(args.policy_gpu)
    _exec_server(cmd, env)


def serve(args) -> NoReturn:
    require(SERVER_SCRIPT.is_file(), f"Missing policy server: {SERVER_SCRIPT}")
    cmd = [
        _policy_python(),
        "-B",
        "-u",
        str(SERVER_SCRIPT),
        "--mode",
        args.mode,
        "--host",
        args.host,
        "--port",
        str(args.port),
        "--steps",
        str(args.steps),
        "--seed",
        str(args.seed),
        "--cpu-threads",
        str(args.cpu_threads),
        "--max-batch-size",
        str(args.max_batch_size),
        "--max-wait-ms",
        str(args.max_wait_ms),
    ]
    if args.checkpoint:
        cmd.extend(["--checkpoint", args.checkpoint])
    if args.sonic_policy:
        cmd.extend(["--sonic-policy", args.sonic_policy])
    if args.initial_prompt:
        cmd.extend(["--initial-prompt", args.initial_prompt])
    if args.no_verify:
        cmd.append("--no-verify")
    if args.compile:
        cmd.append("--compile")
    _exec_server(cmd, _policy_env())


def _cmd_summarize(args) -> int:
    from benchmark.locomanilab import summarize as summarize_lib

    base = Path(args.run_dir).expanduser().resolve() if args.run_dir else ROOT
    return summarize_lib.report(base, args.json)


def main(argv=None):
    if sys.version_info < (3, 10):
        raise RuntimeError("gamma-zero requires Python 3.10 or newer")
    args = parser().parse_args(argv)
    if args.command == "summarize":
        return _cmd_summarize(args)
    if args.command == "verify":
        from benchmark.locomanilab.verify import verify

        return verify(weights=args.weights, videos=args.videos)
    if args.command == "smoke":
        return smoke(args)
    if args.command == "serve":
        return serve(args)
    from benchmark.locomanilab.simulator import run_evaluation

    return run_evaluation(args)


def entry() -> None:
    try:
        code = main()
    except KeyboardInterrupt:
        sys.exit(130)
    except (ValueError, RuntimeError, OSError) as exc:
        if os.getenv("GAMMA_ZERO_DEBUG"):
            raise
        print(f"gamma-zero | {exc}", file=sys.stderr)
        sys.exit(1)
    if isinstance(code, int) and code:
        sys.exit(code)


if __name__ == "__main__":
    entry()
