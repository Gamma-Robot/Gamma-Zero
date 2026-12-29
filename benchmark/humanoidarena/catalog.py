"""HumanoidArena tasks, model settings and the Base episode schedule."""

import hashlib

from gamma_zero.artifacts import ROOT, checked_asset, read, require

MODES = ("single_task", "multi_task")
ASSETS = ROOT / "assets"
ARENA = ROOT / "benchmark" / "humanoidarena"
TASKS = read(ARENA / "configs" / "tasks.json")
PROTOCOL = read(ARENA / "upstream.lock.json")
SHARED = read(ARENA / "configs" / "assets.json")
BY_ENVIRONMENT = {task["environment"]: key for key, task in TASKS.items()}


def asset(name):
    return checked_asset(SHARED, name)


def settings(mode):
    require(mode in MODES, f"Unknown mode {mode}")
    info = read(ROOT / mode / "inference.json")
    items = info["tasks"]
    require(info["mode"] == mode and set(items) == set(TASKS), "Invalid inference manifest")
    for key, cfg in items.items():
        folder = key if mode == "single_task" else "shared"
        require(
            cfg["checkpoint"] == f"checkpoints/{folder}/model.safetensors",
            f"Invalid checkpoint for {key}",
        )
        require(cfg["horizon"] == 48 and cfg["execute_steps"] == 20, f"Invalid horizon for {key}")
        require(cfg["denoise_steps"] > 0 and cfg["temperature"] > 0, f"Invalid sampler for {key}")
    if mode == "multi_task":
        require(
            all(x == next(iter(items.values())) for x in items.values()),
            "Shared policy must be identical across tasks",
        )
    return items


def episode_seed(task, seed, repeat):
    name = TASKS[task]["environment"]
    data = f"{name}|{seed}|{repeat}".encode()
    return int.from_bytes(hashlib.sha256(data).digest()[-4:], "big") & 0x7FFFFFFF


def object_seed(key):
    return key ^ 0x9E3779B185EBCA87

def model_files(mode="all", task=None):
    """All assets needed by the requested Arena policy or policies."""
    require(mode in ("all", *MODES), f"Unknown Arena mode {mode}")
    require(task is None or task in TASKS, f"Unknown Arena task {task}")
    files = {p: v for p, v in SHARED.items() if p.startswith("assets/")}
    for key in MODES if mode == "all" else [mode]:
        configs = settings(key)
        for name in configs if task is None else [task]:
            cfg = configs[name]
            path = key + "/" + cfg["checkpoint"]
            files[path] = {k: cfg[k] for k in ("bytes", "sha256")}
            norm = path.rsplit("/", 1)[0] + "/normalization.json"
            files[norm] = SHARED[norm]
    return files
