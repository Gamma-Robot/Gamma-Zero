"""LocoManiLab simulator and persistent policy server orchestration.

The policy runs in its own Python environment behind a ZMQ server
(``benchmark/locomanilab/server.py``). The official LocoManiLab simulator
(``sim_client.py``) runs in a separate Python environment and talks to that
server. This module launches both without modifying the upstream simulator.
"""

from __future__ import annotations

import csv
import datetime as dt
import json
import os
import queue
import shutil
import signal
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path

from gamma_zero.artifacts import ROOT, dump, read, require
from benchmark.locomanilab import summarize
from benchmark.locomanilab.catalog import (
    DR_LEVELS,
    DR_TO_LEVEL,
    MODES,
    SPLIT_SUITES,
    SUITES,
    resolve_sonic_policy,
    settings,
    tasks_for_suite,
    verify_sonic_controller,
)

INFERENCE_RATE = 50.0 / 48.0  # 1.0416666666666667
ACTION_HORIZON = 64
RENDER_SCALE = 1

COMPILE_CACHE_DIR = "/tmp/gamma_zero_inductor_cache"
TRITON_CACHE_DIR = "/tmp/gamma_zero_triton_cache"

HOST = socket.gethostname()
MAIN_PID = os.getpid()

_VIDEO_INDEX_FIELDS = ["suite", "task", "path", "bytes"]
_TASK_FIELDS = (
    "name",
    "env",
    "scene_id",
    "mode",
    "split",
    "prompt",
    "max_steps",
    "genuine_min_steps",
    "episodes",
    "robot",
    "backend",
    "sonic_ckpt",
    "scene_seed",
    "reset_jitter",
    "reset_object_jitter",
    "jitter_seed",
    "action_horizon",
)

_STOP_EVENT = threading.Event()
_PROCS_LOCK = threading.Lock()
_ACTIVE_PROCS: set[subprocess.Popen] = set()
_MPS_DIRS: list[tuple[Path, Path]] = []
_SESSION_CACHE: dict[str, tuple[int, bool]] = {}


# --------------------------------------------------------------------------- #
# Small helpers
# --------------------------------------------------------------------------- #
def _log(message: str) -> None:
    print(f"[gamma-zero] {message}", flush=True)


def _now() -> str:
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")


def _num(value) -> str:
    if isinstance(value, bool):
        return str(int(value))
    if isinstance(value, float):
        return repr(value)
    return str(value)


def _int_arg(args, name: str, default: int, minimum: int | None = None) -> int:
    raw = getattr(args, name, None)
    value = default if raw is None else int(raw)
    if minimum is not None and value < minimum:
        raise ValueError(f"--{name.replace('_', '-')} must be >= {minimum}")
    return value


def _task_dict(task) -> dict:
    if isinstance(task, dict):
        return dict(task)
    if hasattr(task, "_asdict"):
        return dict(task._asdict())
    out = {}
    for key in _TASK_FIELDS:
        if hasattr(task, key):
            out[key] = getattr(task, key)
    return out


def _field(task, key: str, default=None):
    if isinstance(task, dict):
        return task.get(key, default)
    return getattr(task, key, default)


def _parse_gpus(value) -> list[int]:
    if value is None:
        return []
    if isinstance(value, (list, tuple)):
        items = [int(x) for x in value]
    else:
        items = [int(x.strip()) for x in str(value).split(",") if x.strip()]
    return items


# --------------------------------------------------------------------------- #
# Upstream LocoManiLab paths and simulator command
# --------------------------------------------------------------------------- #
def sim_paths(locomanilab_root) -> dict:
    root = Path(locomanilab_root).expanduser().resolve()
    return {
        "root": root,
        "sim_client": root / "src" / "locomanilab" / "runtime" / "sim_client.py",
        "sim_repo": root / "external" / "humanoid_benchmark",
        "runtime_repo": root / "external" / "g1_backend",
        "default_sonic_policy": root
        / "external"
        / "g1_backend"
        / "checkpoints"
        / "sonic"
        / "v1_1"
        / "g1"
        / "policy.yaml",
    }


def default_sonic_policy(locomanilab_root, sonic_ckpt: str = "v1_1") -> Path:
    root = Path(locomanilab_root).expanduser().resolve()
    return (
        root
        / "external"
        / "g1_backend"
        / "checkpoints"
        / "sonic"
        / str(sonic_ckpt or "v1_1")
        / "g1"
        / "policy.yaml"
    )


def detect_session_id_support(sim_client_path) -> bool:
    """Return True when the upstream ``sim_client.py`` accepts ``--session-id``."""
    if not sim_client_path:
        return False
    path = Path(sim_client_path)
    try:
        mtime = path.stat().st_mtime_ns
    except OSError:
        return False
    key = str(path)
    cached = _SESSION_CACHE.get(key)
    if cached is not None and cached[0] == mtime:
        return cached[1]
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return False
    supported = "--session-id" in text
    _SESSION_CACHE[key] = (mtime, supported)
    return supported


def build_sim_client_cmd(
    task,
    *,
    locomanilab_root,
    sim_python,
    host,
    port,
    video_dir,
    results_json,
    dr,
    sonic_policy,
    episodes_override=None,
    max_steps_override=None,
    render_video=True,
    session_id=None,
    render_gpu=0,
    ort_threads=2,
):
    """Build ``(argv, env)`` for the official LocoManiLab ``sim_client.py``."""
    info = _task_dict(task)
    paths = sim_paths(locomanilab_root)
    root = paths["root"]
    sim_python = str(sim_python)

    if dr not in (None, "") and dr not in DR_LEVELS:
        raise ValueError(f"Invalid domain randomization level {dr!r}; expected one of {DR_LEVELS}")
    dr_level = dr if dr in DR_LEVELS else None

    name = info.get("name") or "<task>"
    env_name = info.get("env")
    require(bool(env_name), f"Task {name} is missing 'env'")
    require(info.get("scene_id") is not None, f"Task {name} is missing 'scene_id'")
    prompt = info.get("prompt") or ""

    episodes = int(episodes_override if episodes_override is not None else info.get("episodes", 20))
    max_steps = int(
        max_steps_override if max_steps_override is not None else info.get("max_steps", 1200)
    )
    action_horizon = int(info.get("action_horizon") or ACTION_HORIZON)
    require(episodes >= 1, f"Task {name} has invalid episodes: {episodes}")
    require(max_steps >= 1, f"Task {name} has invalid max_steps: {max_steps}")

    if sonic_policy is None or str(sonic_policy) == "":
        sonic_policy = default_sonic_policy(root, info.get("sonic_ckpt") or "v1_1")

    cmd = [
        sim_python,
        "-u",
        str(paths["sim_client"]),
        "--policy",
        "server",
        "--host",
        str(host),
        "--port",
        str(int(port)),
        "--backend",
        str(info.get("backend") or "sonic"),
        "--env",
        str(env_name),
        "--prompt",
        str(prompt),
        "--episodes",
        str(episodes),
        "--max-steps",
        str(max_steps),
        "--action-horizon",
        str(action_horizon),
        "--render",
        "video" if render_video else "none",
    ]
    if render_video and video_dir is not None:
        cmd.extend(["--video-dir", str(video_dir)])
    cmd.extend(
        [
            "--inference-rate",
            repr(INFERENCE_RATE),
            "--scene-id",
            str(int(info["scene_id"])),
            "--robot",
            str(info.get("robot") or "G1FloatingBody"),
            "--results-json",
            str(results_json),
            "--genuine-min-steps",
            str(int(info.get("genuine_min_steps") or 0)),
            "--scene-seed",
            str(int(info.get("scene_seed") or 0)),
            "--policy-config",
            str(sonic_policy),
            "--reset-jitter",
            _num(float(info.get("reset_jitter") if info.get("reset_jitter") is not None else 0.0)),
            "--jitter-seed",
            str(int(info.get("jitter_seed") if info.get("jitter_seed") is not None else 0)),
            "--reset-object-jitter",
            _num(
                float(
                    info.get("reset_object_jitter")
                    if info.get("reset_object_jitter") is not None
                    else 0.0
                )
            ),
            "--render-scale",
            str(RENDER_SCALE),
            "--fixed-scene",
        ]
    )
    if dr_level is not None:
        cmd.extend(["--randomize", dr_level, "--randomize-seed", "0"])
    if session_id:
        cmd.extend(["--session-id", str(session_id)])

    env = os.environ.copy()
    for name in ("CUDA_VISIBLE_DEVICES", "CUDA_MPS_PIPE_DIRECTORY", "CUDA_MPS_LOG_DIRECTORY"):
        env.pop(name, None)
    python_paths = [str(paths["runtime_repo"]), str(paths["sim_repo"])]
    existing = env.get("PYTHONPATH")
    if existing:
        python_paths.extend(p for p in existing.split(os.pathsep) if p)
    env["PYTHONPATH"] = os.pathsep.join(dict.fromkeys(python_paths))
    env["MUJOCO_GL"] = "egl"
    env["PYOPENGL_PLATFORM"] = "egl"
    env["MUJOCO_EGL_DEVICE_ID"] = str(int(render_gpu))
    threads = str(max(1, int(ort_threads)))
    env["SIM2REAL_ORT_NUM_THREADS"] = threads
    env["OMP_NUM_THREADS"] = threads
    env["MKL_NUM_THREADS"] = threads
    env["OPENBLAS_NUM_THREADS"] = "1"
    env["NUMEXPR_NUM_THREADS"] = "1"
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["PYTHONUNBUFFERED"] = "1"
    return cmd, env


# --------------------------------------------------------------------------- #
# Process, port, ping and MPS helpers
# --------------------------------------------------------------------------- #
def _kill_proc(proc: subprocess.Popen | None, timeout: float = 5.0) -> None:
    if proc is None or proc.poll() is not None:
        return
    if os.name == "posix":
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
        except OSError:
            try:
                proc.terminate()
            except OSError:
                pass
    else:
        try:
            proc.terminate()
        except OSError:
            pass
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            return
        time.sleep(0.1)
    if proc.poll() is None:
        if os.name == "posix":
            try:
                os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
            except OSError:
                try:
                    proc.kill()
                except OSError:
                    pass
        else:
            try:
                proc.kill()
            except OSError:
                pass


def _register_proc(proc: subprocess.Popen) -> None:
    with _PROCS_LOCK:
        _ACTIVE_PROCS.add(proc)


def _unregister_proc(proc: subprocess.Popen) -> None:
    with _PROCS_LOCK:
        _ACTIVE_PROCS.discard(proc)


def _port_open(port: int, host: str = "127.0.0.1") -> bool:
    connect_host = "127.0.0.1" if host in ("0.0.0.0", "::", "") else host
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.settimeout(0.3)
        return sock.connect_ex((connect_host, int(port))) == 0


def _ping_server(host: str, port: int, timeout_s: float = 2.0) -> bool | None:
    """Send a ZMQ ``ping`` request. Returns None when pyzmq/msgpack_numpy are unavailable."""
    connect_host = "127.0.0.1" if host in ("0.0.0.0", "::", "") else host
    try:
        import msgpack_numpy as mnp
        import zmq
    except ImportError:
        return None
    ctx = zmq.Context.instance()
    sock = ctx.socket(zmq.REQ)
    sock.setsockopt(zmq.LINGER, 0)
    sock.setsockopt(zmq.SNDTIMEO, int(timeout_s * 1000))
    sock.setsockopt(zmq.RCVTIMEO, int(timeout_s * 1000))
    try:
        sock.connect(f"tcp://{connect_host}:{int(port)}")
        sock.send(mnp.packb({"endpoint": "ping", "data": {}}, use_bin_type=True))
        reply = mnp.unpackb(sock.recv(), raw=False)
        return isinstance(reply, dict) and "error" not in reply
    except Exception:
        return False
    finally:
        try:
            sock.close()
        except Exception:
            pass


def clean_compile_cache() -> None:
    """Reset the shared torch.compile caches used by managed policy servers."""
    for directory in (COMPILE_CACHE_DIR, TRITON_CACHE_DIR):
        shutil.rmtree(directory, ignore_errors=True)
        Path(directory).mkdir(parents=True, exist_ok=True)


def start_mps_daemons(gpus, tag: str | None = None) -> dict[int, tuple[Path, Path]]:
    """Start one isolated CUDA MPS control daemon per GPU."""
    exe = shutil.which("nvidia-cuda-mps-control")
    require(exe, "--mps requires nvidia-cuda-mps-control on PATH")
    tag = str(tag or os.getpid())
    mapping: dict[int, tuple[Path, Path]] = {}
    for gpu in gpus:
        pipe_dir = Path(f"/tmp/gamma_zero_mps_{tag}_gpu{gpu}")
        log_dir = Path(f"/tmp/gamma_zero_mps_log_{tag}_gpu{gpu}")
        pipe_dir.mkdir(parents=True, exist_ok=True)
        log_dir.mkdir(parents=True, exist_ok=True)
        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = str(gpu)
        env["CUDA_MPS_PIPE_DIRECTORY"] = str(pipe_dir)
        env["CUDA_MPS_LOG_DIRECTORY"] = str(log_dir)
        subprocess.run(
            [exe, "-d"],
            env=env,
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        mapping[int(gpu)] = (pipe_dir, log_dir)
        _MPS_DIRS.append((pipe_dir, log_dir))
    time.sleep(1.0)
    return mapping


def stop_mps_daemons() -> None:
    exe = shutil.which("nvidia-cuda-mps-control")
    while _MPS_DIRS:
        pipe_dir, log_dir = _MPS_DIRS.pop()
        if exe:
            env = os.environ.copy()
            env["CUDA_MPS_PIPE_DIRECTORY"] = str(pipe_dir)
            env["CUDA_MPS_LOG_DIRECTORY"] = str(log_dir)
            try:
                subprocess.run(
                    [exe],
                    input=b"quit\n",
                    env=env,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    timeout=5,
                )
            except Exception:
                pass
        shutil.rmtree(pipe_dir, ignore_errors=True)
        shutil.rmtree(log_dir, ignore_errors=True)


# --------------------------------------------------------------------------- #
# Managed policy server
# --------------------------------------------------------------------------- #
class ManagedServer:
    """A ZMQ policy server subprocess (``benchmark/locomanilab/server.py``)."""

    def __init__(
        self,
        mode: str,
        *,
        port: int,
        host: str = "127.0.0.1",
        policy_python=None,
        gpu: int = 0,
        mps_pipe: Path | None = None,
        mps_log: Path | None = None,
        compile_model: bool = False,
        max_batch_size: int = 1,
        max_wait_ms: int = 30,
        steps: int | None = None,
        seed: int | None = None,
        sonic_policy=None,
        checkpoint=None,
        initial_prompt: str | None = None,
        cpu_threads: int = 4,
        verify_assets: bool = True,
        log_path=None,
        repo_root=None,
        extra_args=None,
    ):
        require(mode in MODES, f"Unknown mode {mode}")
        self.mode = mode
        self.port = int(port)
        self.host = host
        self.policy_python = str(
            policy_python or os.environ.get("GAMMA_ZERO_PYTHON") or sys.executable
        )
        self.repo_root = Path(repo_root).resolve() if repo_root else ROOT
        self.server_script = self.repo_root / "benchmark" / "locomanilab" / "server.py"
        self.gpu = int(gpu)
        self.mps_pipe = Path(mps_pipe) if mps_pipe is not None else None
        self.mps_log = Path(mps_log) if mps_log is not None else None
        self.compile_model = bool(compile_model)
        self.max_batch_size = max(1, int(max_batch_size))
        self.max_wait_ms = max(0, int(max_wait_ms))
        self.steps = int(steps) if steps is not None else None
        self.seed = int(seed) if seed is not None else None
        self.sonic_policy = str(sonic_policy) if sonic_policy else None
        self.checkpoint = str(checkpoint) if checkpoint else None
        self.initial_prompt = initial_prompt
        self.cpu_threads = int(cpu_threads)
        self.verify_assets = bool(verify_assets)
        self.log_path = (
            Path(log_path) if log_path else (self.repo_root / "runs" / f"server_p{self.port}.log")
        )
        self.extra_args = list(extra_args or [])

        self.proc: subprocess.Popen | None = None
        self._log_fp = None
        self._mu = threading.Lock()

    # -- command / environment ------------------------------------------- #
    def build_cmd(self) -> list[str]:
        cmd = [
            self.policy_python,
            "-B",
            "-u",
            str(self.server_script),
            "--mode",
            self.mode,
            "--host",
            self.host,
            "--port",
            str(self.port),
            "--cpu-threads",
            str(self.cpu_threads),
            "--max-batch-size",
            str(self.max_batch_size),
            "--max-wait-ms",
            str(self.max_wait_ms),
        ]
        if self.checkpoint:
            cmd.extend(["--checkpoint", self.checkpoint])
        if self.sonic_policy:
            cmd.extend(["--sonic-policy", self.sonic_policy])
        if self.steps is not None:
            cmd.extend(["--steps", str(self.steps)])
        if self.seed is not None:
            cmd.extend(["--seed", str(self.seed)])
        if self.initial_prompt:
            cmd.extend(["--initial-prompt", str(self.initial_prompt)])
        if not self.verify_assets:
            cmd.append("--no-verify")
        if self.compile_model:
            cmd.append("--compile")
        cmd.extend(self.extra_args)
        return cmd

    def build_env(self) -> dict[str, str]:
        env = os.environ.copy()
        if self.mps_pipe is not None and self.mps_log is not None:
            env["CUDA_VISIBLE_DEVICES"] = "0"
            env["CUDA_MPS_PIPE_DIRECTORY"] = str(self.mps_pipe)
            env["CUDA_MPS_LOG_DIRECTORY"] = str(self.mps_log)
        else:
            env["CUDA_VISIBLE_DEVICES"] = str(self.gpu)
            env.pop("CUDA_MPS_PIPE_DIRECTORY", None)
            env.pop("CUDA_MPS_LOG_DIRECTORY", None)
        python_paths = [str(self.repo_root / "src"), str(self.repo_root)]
        pydeps = env.get("GAMMA_ZERO_PYDEPS")
        if pydeps:
            python_paths.append(pydeps)
        env["PYTHONPATH"] = os.pathsep.join(dict.fromkeys(python_paths))
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        env["PYTHONUNBUFFERED"] = "1"
        env["HF_HUB_OFFLINE"] = "1"
        env["TRANSFORMERS_OFFLINE"] = "1"
        env["TOKENIZERS_PARALLELISM"] = "false"
        env["OMP_NUM_THREADS"] = "2"
        env["MKL_NUM_THREADS"] = "2"
        env["OPENBLAS_NUM_THREADS"] = "1"
        if self.compile_model:
            for directory in (COMPILE_CACHE_DIR, TRITON_CACHE_DIR):
                Path(directory).mkdir(parents=True, exist_ok=True)
            env["TORCHINDUCTOR_CACHE_DIR"] = COMPILE_CACHE_DIR
            env["TRITON_CACHE_DIR"] = TRITON_CACHE_DIR
            env["TORCHINDUCTOR_FX_GRAPH_CACHE"] = "1"
            env["TORCHINDUCTOR_AUTOGRAD_CACHE"] = "1"
        return env

    # -- lifecycle -------------------------------------------------------- #
    def start(self) -> None:
        with self._mu:
            self._start_locked()

    def _start_locked(self) -> None:
        if self.proc is not None and self.proc.poll() is None:
            return
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        if self._log_fp is not None:
            try:
                self._log_fp.close()
            except OSError:
                pass
        self._log_fp = self.log_path.open("a", encoding="utf-8")
        self._log_fp.write(
            f"\n===== {_now()} START policy server mode={self.mode} gpu={self.gpu} "
            f"port={self.port} =====\n"
        )
        self._log_fp.flush()
        kwargs = {"start_new_session": True} if os.name == "posix" else {}
        self.proc = subprocess.Popen(
            self.build_cmd(),
            cwd=str(self.repo_root),
            env=self.build_env(),
            stdin=subprocess.DEVNULL,
            stdout=self._log_fp,
            stderr=subprocess.STDOUT,
            **kwargs,
        )
        _register_proc(self.proc)

    def ping(self, timeout_s: float = 2.0) -> bool | None:
        return _ping_server(self.host, self.port, timeout_s=timeout_s)

    def wait_ready(self, timeout: float = 900.0) -> bool:
        deadline = time.monotonic() + timeout
        started = time.monotonic()
        while time.monotonic() < deadline:
            if _STOP_EVENT.is_set():
                return False
            if self.proc is None or self.proc.poll() is not None:
                return False
            if _port_open(self.port, self.host):
                status = self.ping(timeout_s=2.0)
                if status is True:
                    return self.proc.poll() is None
                if status is None and time.monotonic() - started > 2.0:
                    return self.proc.poll() is None
            time.sleep(0.5)
        return False

    def ensure_alive(self) -> bool:
        with self._mu:
            if (
                self.proc is not None
                and self.proc.poll() is None
                and _port_open(self.port, self.host)
            ):
                return True
            if _STOP_EVENT.is_set():
                return False
            if self.proc is not None:
                _log(f"WARN  restarting policy server gpu={self.gpu} port={self.port}")
                _kill_proc(self.proc)
                _unregister_proc(self.proc)
                self.proc = None
            self._start_locked()
        return self.wait_ready(timeout=900.0)

    def stop(self) -> None:
        with self._mu:
            if self.proc is not None:
                _kill_proc(self.proc)
                _unregister_proc(self.proc)
                self.proc = None
            if self._log_fp is not None:
                try:
                    self._log_fp.close()
                except OSError:
                    pass
                self._log_fp = None

    def __enter__(self):
        self.start()
        return self

    def __exit__(self, *_exc):
        self.stop()
        return False


# --------------------------------------------------------------------------- #
# Result helpers, planning
# --------------------------------------------------------------------------- #
def task_is_done(results_json, episodes: int) -> bool:
    try:
        data = read(results_json)
    except (OSError, ValueError):
        return False
    if not isinstance(data, dict):
        return False
    results = data.get("results")
    if isinstance(results, list):
        return len(results) >= int(episodes)
    try:
        return int(data.get("episodes") or 0) >= int(episodes)
    except (TypeError, ValueError):
        return False


def _latest_run_dir(mode: str) -> Path | None:
    runs = ROOT / "runs"
    if not runs.is_dir():
        return None
    candidates = [p for p in runs.glob(f"*_{mode}") if p.is_dir()]
    if not candidates:
        return None
    candidates.sort(key=lambda p: (p.name, p.stat().st_mtime))
    return candidates[-1].resolve()


def make_plan(args) -> dict:
    """Pure planner: resolve suites/tasks, output directory and concurrency settings."""
    mode = getattr(args, "mode", None)
    require(mode in MODES, f"Unknown mode {mode!r}")

    gpus_raw = getattr(args, "gpus", None)
    gpus = _parse_gpus("0" if gpus_raw is None else gpus_raw)
    require(len(gpus) >= 1, "--gpus must contain at least one GPU index")
    require(all(g >= 0 for g in gpus), "GPU indices must be non-negative")
    render_gpus_raw = getattr(args, "render_gpus", None)
    render_gpus = gpus if render_gpus_raw is None else _parse_gpus(render_gpus_raw)
    require(len(render_gpus) >= 1, "--render-gpus must contain at least one GPU index")
    require(all(g >= 0 for g in render_gpus), "Render GPU indices must be non-negative")

    servers_per_gpu = _int_arg(args, "servers_per_gpu", 1, minimum=1)
    workers_per_server = _int_arg(args, "workers_per_server", 1, minimum=1)
    base_port = _int_arg(args, "base_port", 5601, minimum=1)
    max_batch_size = _int_arg(args, "max_batch_size", 1, minimum=1)
    max_wait_ms = _int_arg(args, "max_wait_ms", 30, minimum=0)
    stall_timeout_s = _int_arg(args, "stall_timeout_s", 900, minimum=1)
    max_retries = _int_arg(args, "max_retries", 3, minimum=1)
    post_retry_rounds = _int_arg(args, "post_retry_rounds", 2, minimum=0)
    ort_threads_raw = _int_arg(args, "ort_threads", 0, minimum=0)
    port = _int_arg(args, "port", 5550, minimum=1)
    host = getattr(args, "host", None) or "127.0.0.1"

    external_server = bool(getattr(args, "external_server", False))
    mps = bool(getattr(args, "mps", False))
    compile_model = bool(getattr(args, "compile", False))
    no_video = bool(getattr(args, "no_video", False))
    resume = bool(getattr(args, "resume", False))
    no_lpt = bool(getattr(args, "no_lpt", False))
    no_verify = bool(getattr(args, "no_verify", False))

    episodes_override = getattr(args, "episodes", None)
    max_steps_override = getattr(args, "max_steps", None)
    if episodes_override is not None:
        episodes_override = int(episodes_override)
        require(episodes_override >= 1, "--episodes must be >= 1")
    if max_steps_override is not None:
        max_steps_override = int(max_steps_override)
        require(max_steps_override >= 1, "--max-steps must be >= 1")

    task_name = getattr(args, "task", None) or None
    suite_arg = getattr(args, "suite", None)
    if suite_arg in (None, "", "all"):
        if task_name:
            primary = None
            for suite_id in SPLIT_SUITES:
                try:
                    entries = tasks_for_suite(mode, suite_id)
                except Exception:
                    entries = []
                for task_obj, _dr in entries:
                    if _field(task_obj, "name") == task_name:
                        primary = suite_id
                        break
                if primary:
                    break
            requested = [primary] if primary else list(SUITES)
        else:
            requested = list(SUITES)
    else:
        requested = [s.strip() for s in str(suite_arg).split(",") if s.strip()]
        unknown = [s for s in requested if s not in SUITES]
        require(
            not unknown,
            f"Unknown suite(s) {unknown}; choose from {', '.join(SUITES)} or 'all'",
        )
        if not requested:
            raise ValueError("--suite must not be empty")

    jobs: list[dict] = []
    suites_in_plan: list[str] = []
    for suite_id in SUITES:
        if suite_id not in requested:
            continue
        entries = tasks_for_suite(mode, suite_id)
        suite_has_job = False
        for task_obj, dr_level in entries:
            tdict = _task_dict(task_obj)
            name = tdict.get("name") or _field(task_obj, "name")
            require(bool(name), f"Task entry in suite {suite_id} has no name")
            name = str(name)
            if task_name and name != task_name:
                continue
            tdict["name"] = name
            dr = dr_level if dr_level in DR_LEVELS else DR_TO_LEVEL.get(suite_id)
            if dr not in DR_LEVELS:
                dr = None
            episodes = (
                episodes_override
                if episodes_override is not None
                else int(tdict.get("episodes") or 0)
            )
            max_steps = (
                max_steps_override
                if max_steps_override is not None
                else int(tdict.get("max_steps") or 0)
            )
            require(episodes >= 1, f"Task {name} ({suite_id}) has invalid episodes: {episodes}")
            require(max_steps >= 1, f"Task {name} ({suite_id}) has invalid max_steps: {max_steps}")
            jobs.append(
                {
                    "jid": f"{mode}__{suite_id}__{name}",
                    "mode": mode,
                    "suite": suite_id,
                    "task_name": name,
                    "task": tdict,
                    "dr": dr,
                    "episodes": episodes,
                    "max_steps": max_steps,
                    "episodes_override": episodes_override,
                    "max_steps_override": max_steps_override,
                    "results_rel": f"{suite_id}/{name}/results.json",
                    "video_rel": f"videos/{suite_id}/{name}",
                    "log_rel": f"{suite_id}/{name}/sim_client.log",
                    "done": False,
                }
            )
            suite_has_job = True
        if suite_has_job:
            suites_in_plan.append(suite_id)

    if task_name and not jobs:
        raise ValueError(f"Task {task_name!r} not found in {mode} suites: {', '.join(requested)}")
    if not jobs:
        raise ValueError(f"No tasks matched for mode {mode!r}")

    if not no_lpt:
        jobs.sort(key=lambda j: (-j["max_steps"], j["suite"], j["task_name"]))

    timestamp = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%d_%H%M%S")
    output_arg = getattr(args, "output", None)
    if output_arg:
        out = Path(output_arg).expanduser()
        if not out.is_absolute():
            out = Path.cwd() / out
        out = out.resolve()
    elif resume:
        latest = _latest_run_dir(mode)
        require(
            latest is not None,
            f"--resume found no existing runs/*_{mode} directory; pass --output",
        )
        out = latest
    else:
        out = (ROOT / "runs" / f"{timestamp}_{mode}").resolve()
    require(
        not out.is_relative_to(ROOT) or out.is_relative_to(ROOT / "runs"),
        "Use runs/ or an output outside the release",
    )

    if resume:
        for job in jobs:
            job["done"] = task_is_done(out / job["results_rel"], job["episodes"])

    pending_jobs = [j for j in jobs if not j["done"]]

    if external_server:
        server_specs = [
            {"gpu": None, "port": port, "host": host, "external": True},
        ]
        n_workers = workers_per_server
    else:
        server_specs = []
        idx = 0
        for _rep in range(servers_per_gpu):
            for gpu in gpus:
                server_specs.append(
                    {
                        "gpu": int(gpu),
                        "port": int(base_port + idx),
                        "host": "127.0.0.1",
                        "external": False,
                    }
                )
                idx += 1
        n_workers = len(server_specs) * workers_per_server
    ort_threads = ort_threads_raw if ort_threads_raw > 0 else (1 if n_workers >= 36 else 2)

    loc_root = getattr(args, "locomanilab_root", None) or os.environ.get("LOCOMANILAB_ROOT")
    sim_python = getattr(args, "sim_python", None) or os.environ.get("LOCOMANILAB_SIM_PYTHON")
    policy_python = (
        getattr(args, "policy_python", None)
        or os.environ.get("GAMMA_ZERO_PYTHON")
        or sys.executable
    )
    sonic_policy = getattr(args, "sonic_policy", None)

    warnings: list[str] = []
    session_supported = None
    if loc_root:
        session_supported = detect_session_id_support(sim_paths(loc_root)["sim_client"])
        if session_supported is False and workers_per_server > 1:
            warnings.append(
                "sim_client.py does not support --session-id; concurrent workers sharing a "
                "policy server will share its RNG stream. Use --workers-per-server 1 for "
                "strict per-task RNG isolation."
            )
        elif session_supported is None and workers_per_server > 1:
            warnings.append(
                "Could not determine whether sim_client.py supports --session-id; "
                "concurrent workers sharing a policy server require --session-id for strict "
                "per-task RNG isolation."
            )
    elif workers_per_server > 1:
        warnings.append(
            "--workers-per-server > 1: concurrent workers sharing a policy server require "
            "sim_client.py --session-id support for strict per-task RNG isolation."
        )

    resolved_suite = suite_arg
    if resolved_suite in (None, ""):
        resolved_suite = (
            "all"
            if not task_name
            else (requested[0] if len(requested) == 1 else list(suites_in_plan))
        )

    return {
        "mode": mode,
        "task": task_name,
        "suite": resolved_suite,
        "suites": suites_in_plan,
        "jobs": jobs,
        "total_tasks": len(jobs),
        "pending_tasks": len(pending_jobs),
        "completed_tasks": len(jobs) - len(pending_jobs),
        "episodes_total": sum(int(j["episodes"]) for j in jobs),
        "pending_episodes": sum(int(j["episodes"]) for j in pending_jobs),
        "gpus": gpus,
        "render_gpus": render_gpus,
        "servers_per_gpu": servers_per_gpu,
        "workers_per_server": workers_per_server,
        "servers": server_specs,
        "workers": n_workers,
        "ort_threads": ort_threads,
        "external_server": external_server,
        "host": host,
        "port": port,
        "base_port": base_port,
        "mps": mps,
        "compile": compile_model,
        "max_batch_size": max_batch_size,
        "max_wait_ms": max_wait_ms,
        "stall_timeout_s": stall_timeout_s,
        "max_retries": max_retries,
        "post_retry_rounds": post_retry_rounds,
        "no_video": no_video,
        "resume": resume,
        "no_lpt": no_lpt,
        "no_verify": no_verify,
        "locomanilab_root": str(Path(loc_root).expanduser()) if loc_root else None,
        "sim_python": str(sim_python) if sim_python else None,
        "policy_python": str(policy_python),
        "sonic_policy": str(sonic_policy) if sonic_policy else None,
        "session_id_supported": session_supported,
        "warnings": warnings,
        "output": str(out),
        "timestamp": timestamp,
    }


# --------------------------------------------------------------------------- #
# Evaluation runtime
# --------------------------------------------------------------------------- #
def _supervise(proc: subprocess.Popen, log_path: Path, stall_timeout_s: int) -> int:
    """Wait for a sim_client, killing it on request or when its log stalls."""
    try:
        last_size = log_path.stat().st_size
    except OSError:
        last_size = 0
    last_activity = time.monotonic()
    stall_s = max(60, int(stall_timeout_s))
    while True:
        code = proc.poll()
        if code is not None:
            return code
        if _STOP_EVENT.is_set():
            _kill_proc(proc, timeout=3.0)
            return proc.poll() if proc.poll() is not None else -3
        try:
            size = log_path.stat().st_size
        except OSError:
            size = last_size
        if size != last_size:
            last_size = size
            last_activity = time.monotonic()
        elif time.monotonic() - last_activity > stall_s:
            _log(f"WARN  sim_client stalled >{stall_s}s; killing (see {log_path})")
            _kill_proc(proc, timeout=5.0)
            code = proc.poll()
            return code if code is not None else -99
        time.sleep(2.0)


def _write_video_index(out: Path, plan: dict) -> None:
    vroot = out / "videos"
    if not vroot.is_dir():
        return
    rows = []
    seen: set[Path] = set()
    for job in plan["jobs"]:
        vdir = out / job["video_rel"]
        if not vdir.is_dir():
            continue
        for movie in sorted(vdir.glob("*.mp4")):
            if movie in seen:
                continue
            seen.add(movie)
            try:
                size = movie.stat().st_size
            except OSError:
                continue
            rows.append(
                {
                    "suite": job["suite"],
                    "task": job["task_name"],
                    "path": movie.relative_to(out).as_posix(),
                    "bytes": size,
                }
            )
    rows.sort(key=lambda r: r["path"])
    index = vroot / "index.csv"
    tmp = index.with_name(index.name + ".tmp")
    with tmp.open("w", newline="", encoding="utf-8") as fp:
        writer = csv.DictWriter(fp, fieldnames=_VIDEO_INDEX_FIELDS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(index)


def _finalize_output(out: Path, plan: dict, suite_jobs: dict[str, list[dict]] | None = None) -> int:
    if suite_jobs is None:
        suite_jobs = {}
        for job in plan["jobs"]:
            suite_jobs.setdefault(job["suite"], []).append(job)
    for suite, jobs_s in suite_jobs.items():
        if not all(task_is_done(out / j["results_rel"], j["episodes"]) for j in jobs_s):
            continue
        try:
            summary = summarize.summarize_suite(plan["mode"], suite, out / suite)
            dump(out / suite / "summary.json", summary)
        except Exception as exc:
            _log(f"WARN  failed to write summary.json for {suite}: {exc}")
    _write_video_index(out, plan)
    return summarize.report(out)


def _install_signal_handlers() -> dict:
    previous = {}

    def handle(signum, _frame):
        _STOP_EVENT.set()
        _log(f"received signal {signum}; shutting down")
        with _PROCS_LOCK:
            procs = list(_ACTIVE_PROCS)
        for proc in procs:
            _kill_proc(proc, timeout=3.0)
        stop_mps_daemons()

    for name in ("SIGINT", "SIGTERM"):
        sig = getattr(signal, name, None)
        if sig is None:
            continue
        try:
            previous[sig] = signal.getsignal(sig)
            signal.signal(sig, handle)
        except (ValueError, OSError):
            pass
    return previous


def _restore_signal_handlers(previous: dict) -> None:
    for sig, handler in previous.items():
        try:
            signal.signal(sig, handler)
        except (ValueError, OSError):
            pass


def run_evaluation(args) -> int:
    """Run a single-task, single-suite or full multi-GPU evaluation."""
    plan = make_plan(args)
    if bool(getattr(args, "dry_run", False)):
        print(json.dumps(plan, indent=2, allow_nan=False), flush=True)
        return 0

    out = Path(plan["output"])
    resume = bool(plan["resume"])
    if resume:
        out.mkdir(parents=True, exist_ok=True)
    else:
        if out.exists():
            raise ValueError(
                f"Output directory already exists: {out}. Pass --resume or choose a new --output."
            )
        out.mkdir(parents=True, exist_ok=False)
    dump(out / "plan.json", plan)

    for warning in plan["warnings"]:
        _log(f"WARN  {warning}")
    _log(f"Writing fresh results to {out}")

    if plan["pending_tasks"] == 0:
        _log(f"All {plan['total_tasks']} task(s) already complete; finalizing summaries")
        _finalize_output(out, plan)
        return 0

    # -- validate simulator environment ---------------------------------- #
    loc_root = plan["locomanilab_root"]
    require(loc_root, "Set LOCOMANILAB_ROOT or pass --locomanilab-root")
    paths = sim_paths(loc_root)
    require(
        paths["sim_client"].is_file(),
        f"Missing LocoManiLab sim_client.py at {paths['sim_client']}",
    )
    require(paths["sim_repo"].is_dir(), f"Missing LocoManiLab sim repo at {paths['sim_repo']}")
    require(
        paths["runtime_repo"].is_dir(),
        f"Missing LocoManiLab runtime repo at {paths['runtime_repo']}",
    )
    sim_python_arg = plan["sim_python"]
    require(sim_python_arg, "Set LOCOMANILAB_SIM_PYTHON or pass --sim-python")
    sim_python = shutil.which(os.path.expanduser(str(sim_python_arg)))
    if not sim_python:
        candidate = Path(os.path.expanduser(str(sim_python_arg)))
        if candidate.is_file():
            sim_python = str(candidate)
    require(bool(sim_python), f"Simulator Python interpreter not found: {sim_python_arg}")
    sim_python = str(Path(sim_python).absolute())

    sonic_policy = resolve_sonic_policy(plan["sonic_policy"], paths["root"])
    require(
        sonic_policy is not None and Path(sonic_policy).is_file(),
        f"Missing SONIC policy config at {sonic_policy}",
    )
    verify_sonic_controller(sonic_policy)

    session_supported = plan["session_id_supported"]
    if session_supported is None:
        session_supported = detect_session_id_support(str(paths["sim_client"]))

    mode_info = settings(plan["mode"])
    steps = int(mode_info["denoise_steps"])
    seed = int(mode_info["seed"])

    plan_msg = (
        f"mode={plan['mode']} suites={','.join(plan['suites'])} "
        f"pending={plan['pending_tasks']}/{plan['total_tasks']} "
        f"gpus={','.join(map(str, plan['gpus']))} "
        f"render_gpus={','.join(map(str, plan['render_gpus']))} "
        f"workers={plan['workers']} "
        f"mps={'ON' if plan['mps'] else 'OFF'} "
        f"compile={'ON' if plan['compile'] else 'OFF'} "
        f"batch={plan['max_batch_size']} "
        f"session_id={'yes' if session_supported else 'no'}"
    )
    _log(plan_msg)

    _STOP_EVENT.clear()
    previous_handlers = _install_signal_handlers()
    servers: list[ManagedServer] = []
    mps_map: dict[int, tuple[Path, Path]] = {}

    suite_jobs: dict[str, list[dict]] = {}
    for job in plan["jobs"]:
        suite_jobs.setdefault(job["suite"], []).append(job)
    finalized: set[str] = set()
    summary_lock = threading.Lock()

    def maybe_finalize_suite(suite: str) -> None:
        with summary_lock:
            if suite in finalized:
                return
            jobs_s = suite_jobs.get(suite, [])
            if not jobs_s:
                return
            if not all(task_is_done(out / j["results_rel"], j["episodes"]) for j in jobs_s):
                return
            try:
                summary = summarize.summarize_suite(plan["mode"], suite, out / suite)
                dump(out / suite / "summary.json", summary)
                finalized.add(suite)
                _log(f"SUMMARY_OK  |  {plan['mode']}  |  {suite}  |  {summary.get('mean_pct')}%")
            except Exception as exc:
                _log(f"WARN  summary failed for {suite}: {exc}")

    try:
        external = bool(plan["external_server"])
        if external:
            host = plan["host"]
            port = int(plan["port"])
            require(_port_open(port, host), f"No policy server is listening on {host}:{port}")
            status = _ping_server(host, port, timeout_s=5.0)
            require(status is not False, f"Policy server on {host}:{port} failed to answer ping")
            eff_workers = max(1, min(int(plan["workers_per_server"]), plan["pending_tasks"]))
            _log(f"Using external policy server at {host}:{port} with {eff_workers} worker(s)")
        else:
            if plan["mps"]:
                mps_map = start_mps_daemons(plan["gpus"], tag=str(os.getpid()))
            if plan["compile"]:
                for directory in (COMPILE_CACHE_DIR, TRITON_CACHE_DIR):
                    Path(directory).mkdir(parents=True, exist_ok=True)

            eff_workers = max(1, min(int(plan["workers"]), plan["pending_tasks"]))
            server_specs = plan["servers"][: max(1, min(len(plan["servers"]), eff_workers))]
            for spec in server_specs:
                gpu = int(spec["gpu"])
                srv_port = int(spec["port"])
                pipe_dir, log_dir = mps_map.get(gpu, (None, None))
                servers.append(
                    ManagedServer(
                        plan["mode"],
                        port=srv_port,
                        host="127.0.0.1",
                        policy_python=plan["policy_python"],
                        gpu=gpu,
                        mps_pipe=pipe_dir,
                        mps_log=log_dir,
                        compile_model=bool(plan["compile"]),
                        max_batch_size=int(plan["max_batch_size"]),
                        max_wait_ms=int(plan["max_wait_ms"]),
                        steps=steps,
                        seed=seed,
                        sonic_policy=str(sonic_policy),
                        verify_assets=not plan["no_verify"],
                        log_path=out / "logs" / f"server_gpu{gpu}_p{srv_port}.log",
                        repo_root=ROOT,
                    )
                )
            if plan["compile"] and len(servers) > 1:
                _log(
                    f"Priming torch.compile cache on server 0 "
                    f"(gpu={servers[0].gpu} port={servers[0].port})..."
                )
                servers[0].start()
                servers[0].wait_ready(timeout=900.0)
                for srv in servers[1:]:
                    srv.start()
                    if not _STOP_EVENT.is_set():
                        time.sleep(1.0)
            else:
                for idx_srv, srv in enumerate(servers):
                    srv.start()
                    if idx_srv + 1 < len(servers):
                        time.sleep(0.5)
            ready: list[ManagedServer] = []
            for srv in servers:
                if srv.wait_ready(timeout=900.0):
                    ready.append(srv)
                else:
                    _log(
                        f"ERROR server gpu={srv.gpu} port={srv.port} failed to start "
                        f"(see {srv.log_path})"
                    )
                    srv.stop()
            require(bool(ready), "No policy servers became ready; check the logs under logs/")
            servers = ready
            _log(
                f"Ready {len(servers)}/{len(server_specs)} policy server(s); "
                f"starting {min(eff_workers, plan['pending_tasks'])} worker(s)"
            )

        job_q: queue.Queue = queue.Queue()
        for job in plan["jobs"]:
            if not job["done"]:
                job_q.put(job)

        def worker_loop(wid, srv, render_gpu, work_q, round_tag=0):
            while not _STOP_EVENT.is_set():
                try:
                    job = work_q.get_nowait()
                except queue.Empty:
                    return
                rfile = out / job["results_rel"]
                if task_is_done(rfile, job["episodes"]):
                    continue
                taskdir = out / job["suite"] / job["task_name"]
                vdir = out / job["video_rel"]
                log_path = out / job["log_rel"]
                taskdir.mkdir(parents=True, exist_ok=True)
                if not plan["no_video"]:
                    vdir.mkdir(parents=True, exist_ok=True)
                r_pfx = f"r{round_tag}:" if round_tag > 0 else ""
                if srv is not None:
                    srv_tag = f"gpu{srv.gpu}:p{srv.port}"
                else:
                    srv_tag = f"ext@{plan['host']}:{plan['port']}"
                tag = f"{r_pfx}w{wid:02d}@{srv_tag}:render{render_gpu}"
                dr_s = f" (dr:{job['dr']})" if job["dr"] else ""
                _log(f"start [{tag}] {plan['mode']} {job['suite']}{dr_s} :: {job['task_name']}")
                ok = False
                try:
                    for attempt in range(1, int(plan["max_retries"]) + 1):
                        if _STOP_EVENT.is_set():
                            break
                        if srv is not None and not srv.ensure_alive():
                            break
                        host_for_sim = srv.host if srv is not None else plan["host"]
                        port_for_sim = int(srv.port) if srv is not None else int(plan["port"])
                        sid = None
                        if session_supported:
                            sid = f"{job['jid']}__{HOST}__{MAIN_PID}__r{round_tag}__w{wid}__a{attempt}"
                        cmd, env = build_sim_client_cmd(
                            job["task"],
                            locomanilab_root=paths["root"],
                            sim_python=sim_python,
                            host=host_for_sim,
                            port=port_for_sim,
                            video_dir=vdir,
                            results_json=rfile,
                            dr=job["dr"],
                            sonic_policy=sonic_policy,
                            episodes_override=job["episodes_override"],
                            max_steps_override=job["max_steps_override"],
                            render_video=not plan["no_video"],
                            session_id=sid,
                            render_gpu=render_gpu,
                            ort_threads=int(plan["ort_threads"]),
                        )
                        kwargs = {"start_new_session": True} if os.name == "posix" else {}
                        with log_path.open("a", encoding="utf-8") as log_fp:
                            log_fp.write(
                                f"\n===== {_now()} [{tag}] attempt {attempt}/"
                                f"{plan['max_retries']} {job['suite']} {job['task_name']} =====\n"
                            )
                            log_fp.flush()
                            proc = subprocess.Popen(
                                cmd,
                                cwd=str(paths["sim_repo"]),
                                env=env,
                                stdin=subprocess.DEVNULL,
                                stdout=log_fp,
                                stderr=subprocess.STDOUT,
                                **kwargs,
                            )
                            _register_proc(proc)
                            try:
                                code = _supervise(proc, log_path, int(plan["stall_timeout_s"]))
                            finally:
                                _unregister_proc(proc)
                        if code == 0 and task_is_done(rfile, job["episodes"]):
                            ok = True
                            break
                        if _STOP_EVENT.is_set():
                            break
                        time.sleep(min(5 * attempt, 15))
                finally:
                    pass
                if ok:
                    _log(f"done  [{tag}] {plan['mode']} {job['suite']}{dr_s} :: {job['task_name']}")
                    maybe_finalize_suite(job["suite"])
                elif not _STOP_EVENT.is_set():
                    _log(
                        f"FAIL  [{tag}] {plan['mode']} {job['suite']}{dr_s} :: "
                        f"{job['task_name']} (see {log_path})"
                    )

        threads: list[threading.Thread] = []
        for wid in range(eff_workers):
            srv = None if external else servers[wid % len(servers)]
            render_gpu = int(plan["render_gpus"][wid % len(plan["render_gpus"])])
            thread = threading.Thread(
                target=worker_loop, args=(wid, srv, render_gpu, job_q, 0), daemon=False
            )
            thread.start()
            threads.append(thread)
            time.sleep(0.2)
        for thread in threads:
            thread.join()

        for retry_round in range(1, int(plan["post_retry_rounds"]) + 1):
            if _STOP_EVENT.is_set():
                break
            failed = [
                job
                for job in plan["jobs"]
                if not task_is_done(out / job["results_rel"], job["episodes"])
            ]
            if not failed:
                break
            _log(
                f"=== post-pass retry round {retry_round}/{plan['post_retry_rounds']}: "
                f"{len(failed)} task(s) (reusing warm servers) ==="
            )
            time.sleep(2.0)
            retry_q: queue.Queue = queue.Queue()
            for job in failed:
                retry_q.put(job)
            r_workers = max(1, min(len(failed), eff_workers))
            r_threads: list[threading.Thread] = []
            for idx_w in range(r_workers):
                srv = None if external else servers[(idx_w + retry_round) % len(servers)]
                render_gpu = int(
                    plan["render_gpus"][(idx_w + retry_round) % len(plan["render_gpus"])]
                )
                thread = threading.Thread(
                    target=worker_loop,
                    args=(idx_w, srv, render_gpu, retry_q, retry_round),
                    daemon=False,
                )
                thread.start()
                r_threads.append(thread)
                time.sleep(0.2)
            for thread in r_threads:
                thread.join()

        still_failed = [
            job
            for job in plan["jobs"]
            if not task_is_done(out / job["results_rel"], job["episodes"])
        ]
        if still_failed and not _STOP_EVENT.is_set():
            names = ", ".join(f"{j['suite']}/{j['task_name']}" for j in still_failed[:10])
            _log(f"WARN  finished with {len(still_failed)} unfinished task(s): {names}")
        elif not _STOP_EVENT.is_set():
            _log(f"=== {plan['mode']} 100% COMPLETE ({len(plan['jobs'])} tasks) ===")

        for suite in suite_jobs:
            maybe_finalize_suite(suite)
        _finalize_output(out, plan, suite_jobs)
        if _STOP_EVENT.is_set():
            return 130
        return 0 if not still_failed else 1
    finally:
        for srv in servers:
            try:
                srv.stop()
            except Exception:
                pass
        stop_mps_daemons()
        _restore_signal_handlers(previous_handlers)
