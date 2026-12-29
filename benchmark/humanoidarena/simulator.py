"""Launch the official Base evaluation without importing Isaac Sim into the policy."""

import csv
import datetime as dt
import json
import os
import shutil
import subprocess
from pathlib import Path

from benchmark.humanoidarena.catalog import (
    ASSETS,
    PROTOCOL,
    ROOT,
    TASKS,
    episode_seed,
    object_seed,
    read,
    require,
    settings,
)

from gamma_zero.artifacts import check_file, dump
from .server import bridge

CORE_DIR = "isaaclab_twist2_g1"
SCRIPT = PROTOCOL["simulator_entry"]
ROBOT = "assets/robots/g1-29dof_wholebody_dex3/g1_29dof_with_dex3_rev_1_0_m2.usd"
SCENARIOS = "tasks/common_test_config/base_test"


def make_plan(args):
    configs = settings(args.mode)
    tasks = [args.task] if args.task else list(TASKS)
    seeds = [args.seed] if args.seed is not None else PROTOCOL["seeds"]
    count = len(tasks) * len(seeds) * args.repeats
    return dict(
        mode=args.mode,
        profile="base_test",
        tasks={t: configs[t] for t in tasks},
        seeds=seeds,
        repeats_per_seed=args.repeats,
        video_every=1 if args.record_all else PROTOCOL["video_every"],
        episodes=count,
        full_base=(count == 420),
        graph=not args.eager,
        repositories=PROTOCOL["repositories"],
    )


def batch(task, seed, repeats, folder):
    rows = []
    for i in range(repeats):
        rows.append(
            dict(
                seed=seed,
                repeat_idx=i,
                episode_seed=episode_seed(task, seed, i),
                episode_index=seed * 20 + i,
                max_steps=TASKS[task]["max_steps"],
                result_json=str(folder / f"repeat_{i:02d}.json"),
                success_video_dir=str(folder / "video"),
                failure_video_dir=str(folder / "video"),
            )
        )
    return {"episodes": rows}


def simulation_setup(args, tasks):
    if not args.arena_root or not args.sim_python:
        raise ValueError(
            "Set HUMANOIDARENA_ROOT and ISAAC_PYTHON, or pass --arena-root and --sim-python"
        )
    root = Path(args.arena_root).expanduser().resolve(strict=True)
    core = root if root.name == CORE_DIR else root / CORE_DIR
    interpreter = shutil.which(os.path.expanduser(args.sim_python))
    require(
        interpreter, "ISAAC_PYTHON must point to the Python executable in the Isaac Sim environment"
    )
    # Do not resolve a venv symlink to its base interpreter.
    interpreter = Path(interpreter).absolute()
    for rel, hexdigest in PROTOCOL["files"].items():
        check_file(core / rel, {"sha256": hexdigest})
    for task in tasks:
        record = TASKS[task]
        check_file(core / SCENARIOS / record["yaml"], {"sha256": record["yaml_sha256"]})
    for rel, hexdigest in PROTOCOL["sonic"].items():
        check_file(ASSETS / "sonic" / rel, {"sha256": hexdigest})
    require(
        (core / ROBOT).is_file() and (core / "assets/objects").is_dir(),
        "Install the official Arena assets",
    )
    env = os.environ.copy()
    for name in (
        "VISION_RANDOMIZATION",
        "SONIC_VLA_MEASURED_ROBOT_STATE",
        "PYTHONHOME",
        "DISPLAY",
        "WAYLAND_DISPLAY",
        "SONIC_VLA_CHECKPOINT",
        "SONIC_VLA_SERVER_URL",
        "LEROBOT_VLA_TRACE_PATH",
    ):
        env.pop(name, None)
    # Support a single checkout with submodules or dependencies installed alongside it.
    deps = (
        Path(args.deps_root).expanduser().resolve(strict=True)
        if args.deps_root
        else core.parent.parent
    )
    repo = core.parent
    paths = [core]
    for choices in (
        (repo / "GMR", deps / "GMR-pinned", deps / "GMR"),
        (repo / "external/unitree_sdk2_python", deps / "unitree_sdk2_python"),
    ):
        paths.extend(next(([p] for p in choices if p.is_dir()), []))
    for lab in (repo / "external/IsaacLab/source", deps / "IsaacLab/source"):
        if (lab / "isaaclab").is_dir():
            paths.extend(
                lab / x
                for x in (
                    "isaaclab",
                    "isaaclab_tasks",
                    "isaaclab_assets",
                    "isaaclab_rl",
                    "isaaclab_mimic",
                )
            )
            break
    if env.get("PYTHONPATH"):
        paths.extend(Path(p).absolute() for p in env["PYTHONPATH"].split(os.pathsep) if p)
    env.update(
        PROJECT_ROOT=str(core),
        ROBOT_USD_OVERRIDE=str(core / ROBOT),
        SONIC_VLA_ACTION_FORMAT=PROTOCOL["action_format"],
        SONIC_VLA_USE_HEADING_ALIGN="1",
        SONIC_OUTPUT_DELAY_STEPS="0",
        ENABLE_DEPTH="0",
        PYTHONPATH=os.pathsep.join(map(str, dict.fromkeys(paths))),
        PYTHONDONTWRITEBYTECODE="1",
        PYTHONNOUSERSITE="1",
        PYTHONUNBUFFERED="1",
        OMP_NUM_THREADS="2",
        MKL_NUM_THREADS="2",
        OPENBLAS_NUM_THREADS="1",
        NO_PROXY="localhost,127.0.0.1",
        no_proxy="localhost,127.0.0.1",
        VIRTUAL_ENV=str(interpreter.parents[1]),
        PATH=str(interpreter.parent) + os.pathsep + env["PATH"],
        CYCLONEDDS_URI='<CycloneDDS><Domain Id="any"><General><Interfaces><NetworkInterface name="lo"/></Interfaces><AllowMulticast>false</AllowMulticast></General></Domain></CycloneDDS>',
    )
    versions = subprocess.check_output(
        [
            str(interpreter),
            "-B",
            "-c",
            "import importlib.metadata as m,json,sys; print(json.dumps([sys.version_info[:2],m.version('isaacsim'),m.version('onnxruntime')]))",
        ],
        cwd=core,
        env=env,
        text=True,
    )
    py, isaac, ort = json.loads(versions.strip().splitlines()[-1])
    require(
        py == [3, 11] and isaac == PROTOCOL["isaac_sim"],
        f"Expected Python 3.11 and Isaac Sim {PROTOCOL['isaac_sim']}, got {py} and {isaac}",
    )
    print(
        f"Simulator ready  |  Isaac Sim {isaac}  |  ONNX Runtime {ort}  |  SONIC and Base configuration verified",
        flush=True,
    )
    return core, interpreter, env


def simulation_command(core, interpreter, folder, url, task, seed, mode, cfg, video_every):
    scenario = TASKS[task]
    return [
        str(interpreter),
        "-B",
        "-u",
        str(Path(__file__).with_name("sonic_threads.py")),
        str(core / SCRIPT),
        "--task",
        scenario["environment"],
        "--env_config_yaml",
        str(core / SCENARIOS / scenario["yaml"]),
        "--sonic_encoder_path",
        str(ASSETS / "sonic/model_encoder.onnx"),
        "--sonic_decoder_path",
        str(ASSETS / "sonic/model_decoder.onnx"),
        "--lerobot_server_url",
        url,
        "--lerobot_server_timeout",
        "175",
        "--model_label",
        f"gamma-zero-{mode}",
        "--eval_model_path",
        f"{mode}/{cfg['checkpoint']}",
        "--episode_batch_json",
        str(folder / "batch.json"),
        "--seed",
        str(seed),
        "--headless",
        "--enable_cameras",
        "--device",
        "cpu",
        "--max_steps",
        str(scenario["max_steps"]),
        "--record_video_every_n",
        str(video_every),
        "--video_fps",
        str(PROTOCOL["frequency_hz"]),
        "--post_termination_record_steps",
        str(PROTOCOL["post_termination_steps"]),
        "--step_log_every_n",
        "200",
        "--kit_args=--/app/extensions/fsWatcherEnabled=false",
    ]


def group_results(out, task, seed, plan):
    folder = out / task / f"seed_{seed}"
    events = (json.loads(line) for line in (folder / "inference.jsonl").open(encoding="utf-8"))
    rows = []
    for i in range(plan["repeats_per_seed"]):
        f = folder / f"repeat_{i:02d}.json"
        r = read(f)
        key = episode_seed(task, seed, i)
        require(
            r["task"] == TASKS[task]["environment"]
            and r["model_label"] == f"gamma-zero-{plan['mode']}"
            and r["model_path"] == plan["mode"] + "/" + plan["tasks"][task]["checkpoint"],
            f"Model or task mismatch in {f}",
        )
        require(
            (r["episode_seed"], r["seed"], r["repeat_idx"], r["episode_index"])
            == (key, seed, i, 20 * seed + i)
            and r["episode_object_seed"] == object_seed(key)
            and r["episode_object_seed_source"] == "env_seed",
            f"Invalid seeds in {f}",
        )
        reason = r["failure_reason"]
        require(
            reason in ("success", "timeout", "fall")
            and r["success"] == (reason == "success")
            and not r.get("error"),
            f"Invalid simulator outcome in {f}",
        )
        n = r["episode_steps"]
        require(
            0 < n <= r["max_steps"] == TASKS[task]["max_steps"], f"Invalid episode length in {f}"
        )
        recorded = r["episode_index"] % plan["video_every"] == 0
        require(bool(r["video_recorded"]) == recorded, f"Unexpected video flag in {f}")
        video = ""
        if recorded:
            movie = Path(r["video_path"])
            require(movie.is_file() and movie.stat().st_size > 0, f"Missing video for {f}")
            video = str(movie.relative_to(out))
        chunks = (n + 19) // 20
        for requested in (key, None):
            reset = next(events, {})
            require(
                reset.get("event") == "reset"
                and reset["requested"] == requested
                and reset["episode_seed"] == key,
                f"Reset mismatch in {f}",
            )
        for call in range(chunks):
            event = next(events, {})
            require(
                event.get("event") == "infer"
                and event["call"] == call
                and event["episode_seed"] == key
                and event["task"] == task
                and event["shape"] == [20, 66],
                f"Missing policy call {call} in {f}",
            )
        rows.append(
            dict(
                task=task,
                seed=seed,
                repeat=i,
                episode_seed=key,
                object_seed=str(r["episode_object_seed"]),
                success=int(r["success"]),
                outcome=reason,
                steps=n,
                max_steps=r["max_steps"],
                chunks=chunks,
                video=video,
            )
        )
    require(next(events, None) is None, "Extra inference events")
    return rows


def write_scores(out, plan, rows):
    completed = len(rows)
    sums = []
    for key in plan["tasks"]:
        group = [r for r in rows if r["task"] == key]
        if not group:
            continue
        seed_counts = {}
        for seed in PROTOCOL["seeds"]:
            subset = [r for r in group if r["seed"] == seed]
            seed_counts[f"seed_{seed}"] = sum(x["success"] for x in subset) if subset else None
        wins = sum(x["success"] for x in group)
        sums.append(
            dict(
                task=key,
                **seed_counts,
                successes=wins,
                trials=len(group),
                success_rate_pct=round(100 * wins / len(group), 2),
                falls=sum(r["outcome"] == "fall" for r in group),
                timeouts=sum(r["outcome"] == "timeout" for r in group),
                chunks=sum(x["chunks"] for x in group),
            )
        )
    wins = sum(x["successes"] for x in sums)
    rate = round(100 * wins / completed, 2)
    full = completed == 420 and plan["full_base"]
    metrics = dict(
        mode=plan["mode"],
        successes=wins,
        trials=completed,
        success_rate_pct=rate,
        tasks=sums,
        expected_trials=plan["episodes"],
        full_base=full,
        complete=completed == plan["episodes"],
    )
    dump(out / "scores.json", metrics)
    for name, items in (("episodes", rows), ("scores", sums)):
        with (out / f"{name}.csv").open("w", newline="", encoding="utf-8") as fp:
            writer = csv.DictWriter(fp, fieldnames=list(items[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(items)
    label = "Base" if full else "Subset"
    print(
        f"{label}  |  {wins}/{completed} ({rate:.2f}%)  |  {completed}/{plan['episodes']} completed",
        flush=True,
    )
    return metrics


def run(args):
    plan = make_plan(args)
    if args.dry_run:
        print(json.dumps(plan, indent=2))
        return
    tasks = list(plan["tasks"])
    core, interpreter, env = simulation_setup(args, tasks)
    timestamp = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
    out = (
        Path(args.output).expanduser()
        if args.output
        else ROOT / "runs" / f"{args.mode}-{timestamp}"
    ).resolve()
    require(
        not out.is_relative_to(ROOT) or out.is_relative_to(ROOT / "runs"),
        "Use runs/ or an output outside the release",
    )
    out.mkdir(exist_ok=False, parents=True)
    dump(out / "plan.json", plan)
    print(f"Writing fresh results to {out}", flush=True)
    rows = []
    with bridge(args, tasks) as server:
        url = f"http://127.0.0.1:{server.server_port}"
        for task, cfg in plan["tasks"].items():
            print(f"Preparing {args.mode}  |  {task}  |  {cfg['sha256'][:12]}", flush=True)
            info, _ = server.service.dispatch("/prepare", {"task": task})
            require(
                info["mode"] == args.mode
                and info["task"] == task
                and all(info[k] == v for k, v in cfg.items()),
                f"Wrong inference settings for {task}",
            )
            dump(out / task / "runtime.json", info)
            for seed in plan["seeds"]:
                folder = out / task / f"seed_{seed}"
                dump(folder / "batch.json", batch(task, seed, args.repeats, folder))
                log = folder / "simulator.log"
                print(f"{task}  |  Seed {seed}  |  {args.repeats} episodes  |  {log}", flush=True)
                cmd = simulation_command(
                    core, interpreter, folder, url, task, seed, args.mode, cfg, plan["video_every"]
                )
                env["LEROBOT_VLA_TRACE_PATH"] = str(folder / "client.jsonl")
                with (folder / "inference.jsonl").open("xb") as journal, log.open("xb") as fp:
                    server.journal = journal
                    try:
                        result = subprocess.run(
                            cmd,
                            cwd=core,
                            env=env,
                            stdin=subprocess.DEVNULL,
                            stdout=fp,
                            stderr=subprocess.STDOUT,
                        )
                    finally:
                        server.journal = None
                if result.returncode:
                    raise RuntimeError(f"Simulator exited with {result.returncode}. See {log}")
                rows.extend(group_results(out, task, seed, plan))
                write_scores(out, plan, rows)
    print(f"Results saved in {out}", flush=True)
