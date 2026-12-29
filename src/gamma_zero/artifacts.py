"""Shared file checks and paths. No simulator or Torch imports."""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]


def read(path: Path | str) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def require(condition: Any, message: str) -> None:
    if not condition:
        raise ValueError(message)


def sha256(path: Path | str) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as fp:
        for chunk in iter(lambda: fp.read(8 * 1024**2), b""):
            h.update(chunk)
    return h.hexdigest()


def check_file(path: Path | str, spec: dict[str, Any], *, full: bool = True) -> Path:
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Missing {path}. Check the release files and the model snapshot.")
    if "bytes" in spec and path.stat().st_size != int(spec["bytes"]):
        raise ValueError(
            f"Wrong file size for {path}. Check for a partial download or Git LFS pointer."
        )
    if full:
        require("sha256" in spec, f"Missing SHA-256 for {path}")
        require(sha256(path) == spec["sha256"], f"SHA-256 mismatch for {path}")
    return path


def dump(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def checked_asset(table, rel, *, verify=True):
    name = Path(rel)
    require(not name.is_absolute() and ".." not in name.parts, f"Invalid asset name {rel}")
    key = name.as_posix()
    require(key in table, f"No checksum for {key}")
    path = ROOT / name
    if verify:
        return check_file(path, table[key])
    require(path.is_file(), f"Missing asset {path}")
    return path


def verify_inventory(benchmark, modes, entries, *, weights=False, videos=False):
    """Check the code and archives in scope. Large binary files have separate checks."""
    inventory = ROOT / "SHA256SUMS"
    if not inventory.is_file():
        raise FileNotFoundError(f"Missing release manifest {inventory}")
    visited = {}
    prefixes = tuple(f"{mode}/" for mode in modes) + (
        f"benchmark/{benchmark}/",
        f"examples/{benchmark}/",
        "src/",
        "tools/",
        "licenses/",
        "docs/",
        "benchmark/__init__.py",
        "benchmark/run_eval.py",
    )
    for line in inventory.read_text(encoding="utf-8").splitlines():
        digest, name = line.split("  ", 1)
        require(
            len(digest) == 64
            and all(c in "0123456789abcdef" for c in digest)
            and name
            and name not in visited
            and not Path(name).is_absolute()
            and ".." not in Path(name).parts,
            f"Invalid checksum row for {name}",
        )
        visited[name] = digest
        if name in entries:
            require(digest == entries[name]["sha256"], f"Model manifest mismatch for {name}")
        elif not name.endswith(".mp4") and ("/" not in name or name.startswith(prefixes)):
            check_file(ROOT / name, {"sha256": digest})
    require(set(entries) <= visited.keys(), f"Incomplete {benchmark} model inventory")
    require(
        {"run.sh", f"benchmark/{benchmark}/run_eval.py"} <= visited.keys(), "Missing entry points"
    )
    print(f"{benchmark}  |  checked release files and model manifests", flush=True)

    for name, meta in entries.items():
        path = ROOT / name
        is_weight = path.suffix == ".safetensors"
        if not is_weight or weights or path.is_file():
            check_file(path, meta, full=weights or not is_weight)
    if not weights:
        print("Use --weights to require and hash every model file.")
    for mode in modes:
        verify_recordings(ROOT / mode, visited, required=videos)


def table(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as fp:
        return list(csv.DictReader(fp))


def verify_recordings(base: Path, inventory: dict[str, str], *, required: bool) -> None:
    """Check the video list against the full manifest even on a source-only installation."""
    mode = base.name
    rows = table(base / "videos/index.csv")
    indexed = {}
    for row in rows:
        name = row["video"]
        path = Path(name)
        require(
            path.parts[:1] == ("videos",)
            and ".." not in path.parts
            and path.suffix == ".mp4"
            and path.as_posix() == name
            and name not in indexed,
            f"Invalid recording path {name!r} in {mode}",
        )
        if "bytes" in row:
            require(int(row["bytes"]) > 0, f"Invalid file size for {name}")
        indexed[name] = row["sha256"]
    prefix = f"{mode}/"
    expected = {
        k[len(prefix) :]: v
        for k, v in inventory.items()
        if k.startswith(prefix) and k.endswith(".mp4")
    }
    require(indexed and indexed == expected, f"Recording manifest mismatch in {mode}")
    media = {p.relative_to(base).as_posix() for p in (base / "videos").rglob("*.mp4")}
    if not required and not media:
        print(f"{mode}  |  {len(rows):,} recordings indexed, media not installed", flush=True)
        return
    require(media == indexed.keys(), f"Missing or extra recordings in {mode}/videos")
    for row in rows:
        check_file(base / row["video"], row, full=required or "bytes" not in row)
    print(f"{mode}  |  {len(rows):,} recordings checked", flush=True)
