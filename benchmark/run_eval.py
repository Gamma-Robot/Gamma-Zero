"""Route each request to exactly one benchmark without importing Torch at startup."""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]

HELP = """gamma-zero  |  Unitree G1

Usage
  ./run.sh humanoidarena {single_task,multi_task,smoke,serve,scores,verify} ...
  ./run.sh locomanilab   {atomic,compositional,smoke,serve,summarize,verify} ...
  ./run.sh verify [--weights] [--videos]

Examples
  ./run.sh humanoidarena smoke single_task --task HSI_boxing
  ./run.sh locomanilab smoke atomic
  ./run.sh humanoidarena multi_task --dry-run
  ./run.sh locomanilab compositional --suite seen --dry-run

Each benchmark accepts --help. The four policy modes also work without a prefix.
"""


def route(args):
    if args[0] in ("humanoidarena", "locomanilab"):
        return args[0], args[1:]
    if args[0] == "verify":
        return "both", args
    # Keep the original command lines and Arena's SSH worker compatible.
    mode = args[1] if args[0] in ("smoke", "serve") and len(args) > 1 else args[0]
    if mode in ("atomic", "compositional", "summarize"):
        return "locomanilab", args
    if args[0] in ("single_task", "multi_task", "scores", "smoke", "serve", "worker"):
        return "humanoidarena", args
    raise SystemExit(f"Unknown command {args[0]!r}. Run ./run.sh --help")


def main():
    if sys.version_info < (3, 10):
        sys.exit("gamma-zero requires Python 3.10 or newer")
    if len(sys.argv) == 1 or sys.argv[1] in ("-h", "--help"):
        print(HELP)
        return
    suite, args = route(sys.argv[1:])
    if suite == "both":
        parser = argparse.ArgumentParser(
            prog="./run.sh verify", description="Check both HumanoidArena and LocoManiLab archives."
        )
        parser.add_argument(
            "--weights", action="store_true", help="Require and hash all model files"
        )
        parser.add_argument("--videos", action="store_true", help="Require and hash all recordings")
        parser.parse_args(args[1:])
    sys.argv[1:] = args or ["--help"]
    if suite in ("humanoidarena", "both"):
        from benchmark.humanoidarena.run_eval import entry

        entry()
    if suite in ("locomanilab", "both"):
        from benchmark.locomanilab.run_eval import entry

        entry()


if __name__ == "__main__":
    main()
