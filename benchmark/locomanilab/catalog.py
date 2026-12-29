"""Paths, checksums and the public LocoManiLab task schedule."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from gamma_zero.artifacts import ROOT, check_file, checked_asset, read, require

MODES = ("atomic", "compositional")
SPLIT_SUITES = ("seen", "unseen_task", "unseen_scene")
DR_LEVELS = ("mild", "standard", "stress")
DR_SUITES = {level: f"dr_{level}" for level in DR_LEVELS}
DR_TO_LEVEL = {suite: level for level, suite in DR_SUITES.items()}
SUITES = (*SPLIT_SUITES, *DR_SUITES.values())

TASKS_CONFIG = Path("benchmark/locomanilab/configs/tasks.json")
SONIC_V1_1 = Path("external/g1_backend/checkpoints/sonic/v1_1/g1/policy.yaml")
SONIC_FILES = ("policy.yaml", "model_encoder.onnx", "model_decoder.onnx")
HEX = frozenset("0123456789abcdef")


def checksums() -> dict[str, dict[str, Any]]:
    path = ROOT / "benchmark/locomanilab/configs/assets.json"
    require(path.is_file(), f"Missing checksum manifest {path}")
    table = read(path)
    require(isinstance(table, dict), f"Invalid checksum manifest {path}")
    return table


def asset(rel: Path | str, verify: bool = True) -> Path:
    return checked_asset(checksums(), rel, verify=verify)


def settings(mode: str) -> dict[str, Any]:
    require(mode in MODES, f"Unknown mode {mode!r}; expected one of {MODES}")
    path = ROOT / mode / "inference.json"
    require(path.is_file(), f"Missing inference manifest {path}")
    info = read(path)
    require(isinstance(info, dict), f"Invalid inference manifest {path}")
    require(info.get("mode") == mode, f"Invalid mode in {path}")
    for key in ("checkpoint", "normalization", "prompts", "prompts_index"):
        require(
            isinstance(info.get(key), str)
            and bool(info[key])
            and not Path(info[key]).is_absolute()
            and ".." not in Path(info[key]).parts,
            f"Missing {key} in {path}",
        )
    require(info.get("horizon") == 48, f"Invalid horizon in {path}")
    require(info.get("action_horizon") == 64, f"Invalid action horizon in {path}")
    require(int(info.get("denoise_steps", 0)) > 0, f"Invalid sampler in {path}")
    require(isinstance(info.get("bytes"), int) and info["bytes"] > 0, f"Invalid size in {path}")
    digest = info.get("sha256")
    require(
        isinstance(digest, str) and len(digest) == 64 and set(digest) <= HEX,
        f"Invalid SHA-256 in {path}",
    )
    rate = info.get("inference_rate_hz")
    require(
        isinstance(rate, (int, float)) and abs(float(rate) - 50.0 / 48.0) < 1e-6,
        f"Invalid inference rate in {path}",
    )
    require(isinstance(info.get("seed"), int), f"Invalid seed in {path}")
    controller = info.get("controller")
    require(
        isinstance(controller, str) and bool(controller),
        f"Missing controller in {path}",
    )
    return info


def load_tasks_config() -> dict[str, Any]:
    path = ROOT / TASKS_CONFIG
    require(path.is_file(), f"Missing task config {path}")
    cfg = read(path)
    require(isinstance(cfg, dict), f"Invalid task config {path}")
    protocol = cfg.get("protocol")
    require(isinstance(protocol, dict), f"Missing protocol in {path}")
    suites = cfg.get("suites")
    tasks = cfg.get("tasks")
    require(isinstance(suites, dict), f"Missing suites in {path}")
    require(isinstance(tasks, dict), f"Missing tasks in {path}")
    for mode in MODES:
        entries = suites.get(mode)
        require(isinstance(entries, list), f"Missing suites for mode {mode!r} in {path}")
        for entry in entries:
            require(
                isinstance(entry, dict) and isinstance(entry.get("id"), str),
                f"Invalid suite entry for mode {mode!r} in {path}",
            )
            require(
                isinstance(entry.get("split"), str),
                f"Invalid split for suite {entry['id']!r} in {path}",
            )
    for name, task in tasks.items():
        require(isinstance(task, dict), f"Invalid task {name!r} in {path}")
        require(task.get("mode") in MODES, f"Unknown mode for task {name!r} in {path}")
        require(isinstance(task.get("split"), str), f"Missing split for task {name!r}")
    return cfg


def tasks_for_suite(mode: str, suite_id: str) -> list[tuple[dict[str, Any], str | None]]:
    require(mode in MODES, f"Unknown mode {mode!r}; expected one of {MODES}")
    require(suite_id in SUITES, f"Unknown suite {suite_id!r}; expected one of {SUITES}")
    cfg = load_tasks_config()
    entries = cfg["suites"][mode]
    entry = next((item for item in entries if item["id"] == suite_id), None)
    require(entry is not None, f"Suite {suite_id!r} is unavailable for mode {mode!r}")
    split = entry["split"]
    dr = entry.get("dr")
    selected: list[tuple[dict[str, Any], str | None]] = []
    for task in cfg["tasks"].values():
        if task["mode"] != mode or task["split"] != split:
            continue
        if task.get("dr") is not None and task["dr"] != dr:
            continue
        selected.append((task, dr))
    require(selected, f"No tasks for suite {suite_id!r} in mode {mode!r}")
    return selected


def verify_sonic_controller(
    sonic_policy_path: Path | str, protocol: dict[str, Any] | None = None
) -> Path:
    path = Path(sonic_policy_path).expanduser()
    if path.is_dir():
        path = path / "policy.yaml"
    require(path.name == "policy.yaml", f"Expected a SONIC policy.yaml path, got {path}")
    if protocol is None:
        protocol = load_tasks_config()["protocol"]
    require(isinstance(protocol, dict), "Invalid SONIC protocol specification")
    if "sonic_controller_files" not in protocol and isinstance(protocol.get("protocol"), dict):
        protocol = protocol["protocol"]
    specs = protocol.get("sonic_controller_files")
    require(isinstance(specs, dict), "Missing sonic_controller_files in protocol")
    for name in SONIC_FILES:
        require(name in specs, f"Missing controller checksum for {name}")
    for name, spec in specs.items():
        require(name in SONIC_FILES, f"Unexpected SONIC controller file {name!r}")
        require(isinstance(spec, dict), f"Invalid controller checksum for {name}")
        target = path if name == "policy.yaml" else path.with_name(name)
        check_file(target, spec)
    return path


def resolve_sonic_policy(
    explicit: Path | str | None = None, locomanilab_root: Path | str | None = None
) -> Path | None:
    raw = explicit if explicit is not None else os.environ.get("GAMMA_ZERO_SONIC_POLICY")
    if raw:
        path = Path(raw).expanduser()
        if path.is_dir():
            path = path / "policy.yaml"
        return path.resolve()
    lml_root = (
        locomanilab_root if locomanilab_root is not None else os.environ.get("LOCOMANILAB_ROOT")
    )
    if lml_root:
        candidate = Path(lml_root).expanduser() / SONIC_V1_1
        if candidate.is_file():
            return candidate.resolve()
    candidate = ROOT / SONIC_V1_1
    return candidate.resolve() if candidate.is_file() else None


def model_files(mode="all"):
    """Use only the prompt table and normalization belonging to each selected policy."""
    require(mode in ("all", *MODES), f"Unknown LocoManiLab mode {mode}")
    table = checksums()
    files = {
        p: table[p]
        for p in ("assets/architecture.json", "assets/vae.safetensors", TASKS_CONFIG.as_posix())
    }
    for key in MODES if mode == "all" else [mode]:
        info = settings(key)
        path = key + "/" + info["checkpoint"]
        files[path] = {k: info[k] for k in ("bytes", "sha256")}
        for field in ("normalization", "prompts", "prompts_index"):
            rel = info[field]
            rel = rel if rel.startswith("assets/") else key + "/" + rel
            require(rel in table, f"Missing checksum for {rel}")
            files[rel] = table[rel]
    return files
