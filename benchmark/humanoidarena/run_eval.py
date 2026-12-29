"""Command line entry points. Inspection and simulation orchestration use the standard library."""

import argparse
import json
import os
import sys
from pathlib import Path

if __name__ == "__main__":
    if sys.version_info < (3, 10):
        sys.exit("gamma-zero requires Python 3.10 or newer")
    root = Path(__file__).resolve().parents[2]
    sys.path[:0] = [str(root / "src"), str(root)]

from benchmark.humanoidarena.catalog import MODES, ROOT, TASKS, read, require


def gpu(parser):
    parser.add_argument(
        "--policy-gpu",
        type=int,
        help="CUDA device index on the policy host (default uses its first visible device)",
    )
    parser.add_argument("--eager", action="store_true", help="Disable CUDA graph replay")


def parser():
    main = argparse.ArgumentParser(prog="./run.sh humanoidarena", description="gamma-zero  |  HumanoidArena Base")
    sub = main.add_subparsers(dest="command", required=True)
    for mode, desc in zip(MODES, ("One checkpoint per task", "One shared checkpoint"), strict=True):
        p = sub.add_parser(mode, help=desc)
        p.set_defaults(mode=mode)
        p.add_argument("--task", choices=tuple(TASKS), help="Default runs all seven tasks")
        p.add_argument("--seed", type=int, choices=(0, 1, 2), help="Default runs all three seeds")
        p.add_argument(
            "--repeats",
            type=int,
            default=20,
            metavar="N",
            help="First N repeats of each seed (1 to 20)",
        )
        p.add_argument(
            "--record-all",
            action="store_true",
            help="Record an MP4 for every episode (default records the first per task and seed)",
        )
        p.add_argument("--output", help="New output directory (default runs/<mode>-<timestamp>)")
        p.add_argument(
            "--dry-run",
            action="store_true",
            help="Print the schedule without loading models or Isaac Sim",
        )
        p.add_argument(
            "--arena-root", default=os.getenv("HUMANOIDARENA_ROOT"), help="HumanoidArena checkout"
        )
        p.add_argument(
            "--deps-root",
            default=os.getenv("ARENA_DEPS_ROOT"),
            help="Optional directory containing IsaacLab, GMR and unitree_sdk2_python",
        )
        p.add_argument(
            "--sim-python",
            default=os.getenv("ISAAC_PYTHON"),
            help="Python executable in the Isaac Sim 5.1 environment",
        )
        p.add_argument("--ssh", help="Launch the policy on this SSH alias or user@host")
        p.add_argument("--ssh-port", type=int)
        p.add_argument("--ssh-config", help="Optional local SSH config file")
        p.add_argument("--remote-root", help="gamma-zero path on the policy host")
        gpu(p)
    for cmd, desc in (
        ("smoke", "Load and exercise a policy without a simulator"),
        ("serve", "Run a loopback HTTP policy server"),
        ("worker", "Serve the evaluation runner over standard I/O"),
    ):
        p = sub.add_parser(cmd, help=desc)
        p.add_argument("mode", choices=MODES)
        p.add_argument("--task", choices=tuple(TASKS), help="Restrict the policy to one task")
        gpu(p)
        if cmd == "serve":
            p.add_argument("--port", type=int, default=8080)
            p.add_argument("--log", help="Write inference records to a new JSONL file")
        if cmd == "smoke":
            p.add_argument(
                "--require-exact",
                action="store_true",
                help="Require an exact match with the H100 reference hashes",
            )
    v = sub.add_parser("verify", help="Recompute archived results and check release integrity")
    v.add_argument(
        "--weights", action="store_true", help="Also hash every model and shared inference file"
    )
    v.add_argument("--videos", action="store_true", help="Require all 42 original recordings")
    sub.add_parser("scores", help="Print archived scores")
    return main


def scores():
    data = [read(ROOT / mode / "scores.json") for mode in MODES]
    print(f"{'HumanoidArena Base':<25}{'Single task':>18}{'Multi task':>18}")

    def show(label, results):
        print(
            f"{label:<25}"
            + "".join(
                f"{row['successes']:>4}/{row['trials']:<3} {row['success_rate_pct']:>6.2f}%  "
                for row in results
            )
        )

    for key in TASKS:
        show(TASKS[key]["name"], [next(t for t in x["tasks"] if t["task"] == key) for x in data])
    show("Overall", data)


def smoke(args):
    import torch

    from benchmark.humanoidarena.policy import Policy, digest, run_example

    expected = read(ROOT / "examples/humanoidarena/expected.json")[args.mode]
    policy = Policy(args.mode, eager=args.eager)
    for task in [args.task] if args.task else list(TASKS):
        result = run_example(policy, task)
        sha = digest(result)
        matches = sha == expected[task]
        print(
            json.dumps(
                {
                    **policy.info(),
                    "chunks": 2,
                    "shape": list(result.shape[1:]),
                    "reset_ok": True,
                    "output_sha256": sha,
                    "exact_h100_match": matches,
                    "peak_allocated_gib": round(torch.cuda.max_memory_allocated() / 2**30, 3),
                }
            ),
            flush=True,
        )
        if args.require_exact:
            require(matches, f"Output differs from the H100 reference for {task}")


def main():
    args = parser().parse_args()
    if args.command == "scores":
        return scores()
    if args.command == "verify":
        from benchmark.humanoidarena.verify import verify

        return verify(weights=args.weights, videos=args.videos)
    if args.policy_gpu is not None:
        require(args.policy_gpu >= 0, "Invalid CUDA index")
    if args.command in MODES:
        from benchmark.humanoidarena.simulator import run

        require(1 <= args.repeats <= 20, "--repeats must be between 1 and 20")
        require(
            args.ssh or not (args.ssh_port or args.ssh_config or args.remote_root),
            "Remote options require --ssh",
        )
        return run(args)
    if args.policy_gpu is not None:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(args.policy_gpu)
    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[name] = "1"
    if args.command == "smoke":
        return smoke(args)
    from benchmark.humanoidarena.server import serve, worker

    if args.command == "worker":
        return worker(args.mode, args.eager, args.task)
    return serve(args)


def entry():
    try:
        main()
    except KeyboardInterrupt:
        sys.exit(130)
    except (ValueError, RuntimeError, OSError) as exc:
        if os.getenv("GAMMA_ZERO_DEBUG"):
            raise
        print(f"gamma-zero | {exc}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    entry()
