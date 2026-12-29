"""Install verified inference assets from a local snapshot or an HTTPS release root."""

import argparse
import hashlib
import os
import shutil
import sys
import tempfile
import urllib.parse
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]
from gamma_zero.artifacts import check_file, require
from benchmark.humanoidarena import catalog as arena
from benchmark.locomanilab import catalog as loco

MODES = (*arena.MODES, *loco.MODES)


def wanted(mode="all", task=None, benchmark=None):
    """Select one mode, all modes of a benchmark, or the deduplicated full release."""
    require(mode in (*MODES, "all"), f"Unknown mode {mode!r}")
    require(benchmark in (None, "humanoidarena", "locomanilab"), "Unknown benchmark")
    if mode != "all" or task is not None:
        selected = "locomanilab" if mode in loco.MODES else "humanoidarena"
        require(benchmark in (None, selected), f"Mode {mode} does not belong to {benchmark}")
        benchmark = selected
    require(task is None or benchmark == "humanoidarena", "--task is only for HumanoidArena")
    files = {}
    if benchmark in (None, "humanoidarena"):
        files.update(arena.model_files(mode, task))
    if benchmark in (None, "locomanilab"):
        for name, meta in loco.model_files(mode).items():
            require(name not in files or files[name] == meta, f"Conflicting assets for {name}")
            files[name] = meta
    for name in files:
        path = Path(name)
        require(not path.is_absolute() and ".." not in path.parts, f"Invalid path {name!r}")
    return files


def open_source(source, name):
    parts = urllib.parse.urlsplit(source)
    if not parts.scheme:
        return (Path(source).expanduser() / name).open("rb")
    require(
        parts.scheme == "https"
        and parts.hostname
        and not (parts.query or parts.fragment or parts.username or parts.password),
        "Use a local directory or an HTTPS release root without credentials or query parameters",
    )
    url = source.rstrip("/") + "/" + urllib.parse.quote(name)
    return urllib.request.urlopen(url, timeout=120)


def install(target, source, name, meta):
    if target.exists():
        check_file(target, meta)
        return "verified"
    target.parent.mkdir(parents=True, exist_ok=True)
    require(
        shutil.disk_usage(target.parent).free >= meta["bytes"], f"Insufficient disk space for {name}"
    )
    tmp = None
    try:
        h = hashlib.sha256()
        with (
            open_source(source, name) as src,
            tempfile.NamedTemporaryFile(
                dir=target.parent, prefix=target.name + ".partial-", delete=False
            ) as dst,
        ):
            tmp = Path(dst.name)
            for data in iter(lambda: src.read(8 * 1024**2), b""):
                require(dst.tell() + len(data) <= meta["bytes"], f"Unexpected length for {name}")
                dst.write(data)
                h.update(data)
            require(
                dst.tell() == meta["bytes"] and h.hexdigest() == meta["sha256"],
                f"Integrity check failed for {name}",
            )
        tmp.chmod(0o644)
        os.link(tmp, target)
    finally:
        if tmp is not None:
            tmp.unlink(missing_ok=True)
    return "installed"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "source",
        nargs="?",
        help="Directory or HTTPS URL containing assets/ and the policy directories",
    )
    p.add_argument("--mode", choices=("all", *MODES), default="all")
    p.add_argument("--benchmark", choices=("humanoidarena", "locomanilab"))
    p.add_argument("--task", choices=tuple(arena.TASKS))
    p.add_argument(
        "--list", action="store_true", help="Print the expected relative file names without copying"
    )
    args = p.parse_args()
    files = wanted(args.mode, args.task, args.benchmark)
    if args.list:
        print("\n".join(sorted(files)))
        return
    if not args.source:
        p.error("provide a release source or use --list")
    for name, meta in files.items():
        print(f"{name}  |  {meta['bytes'] / 1024**2:,.2f} MiB", flush=True)
        print(install(ROOT / name, args.source, name, meta), flush=True)


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError) as exc:
        sys.exit(f"gamma-zero | {exc}")
