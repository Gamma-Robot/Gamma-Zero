"""Offline consistency checks. All archived results can be audited with the standard library."""

import gzip
import hashlib
import json
import math
import re
import struct

from gamma_zero.artifacts import table, verify_inventory
from .catalog import (
    MODES,
    ROOT,
    TASKS,
    model_files,
    episode_seed,
    object_seed,
    read,
    require,
    settings,
)

EXPECTED = {"single_task": 357, "multi_task": 314}
DIGEST = re.compile(r"[0-9a-f]{64}")


def f32_hash(values):
    return hashlib.sha256(struct.pack(f"<{len(values)}f", *values)).hexdigest()


def verify_event(x, task, row, call, prev):
    label = f"{task} seed {row['seed']} repeat {row['repeat']} call {call}"
    require(
        all(x[k] == row[k] for k in ("seed", "repeat", "episode_seed")) and x["call"] == call,
        f"Incorrect chunk order for {label}",
    )
    require(
        x["shape"] == [20, 66]
        and len(x["previous_hand"]) == len(x["next_hand"]) == 14
        and x["previous_hand"] == prev,
        f"Invalid controller history for {label}",
    )
    require(
        len(x["observation_state"]) == 64 and f32_hash(x["observation_state"]) == x["state_hash"],
        f"State fingerprint mismatch for {label}",
    )
    require(
        len(x["first_action"]) == 66 and f32_hash(x["first_action"]) == x["first_hash"],
        f"Action fingerprint mismatch for {label}",
    )
    require(
        DIGEST.fullmatch(x["action_hash"])
        and DIGEST.fullmatch(x["rgb_sha256"])
        and math.isfinite(x["wall_s"])
        and x["wall_s"] >= 0,
        f"Invalid request metadata for {label}",
    )
    grip = x["grip"]
    require(
        len(grip) == 20 and all(len(pair) == 2 and all(0 <= v <= 1 for v in pair) for pair in grip),
        f"Invalid hand targets for {label}",
    )
    require(
        [v >= 0.5 for v in grip[0]] == x["first_action"][-2:]
        and [v >= 0.5 for v in grip[-1]] == x["last_closed"]
        and x["closed_count"] == [sum(pair[k] >= 0.5 for pair in grip) for k in (0, 1)],
        f"Hand state mismatch for {label}",
    )
    return x["next_hand"]


def verify_clip(row, clip):
    for k in ("task", "seed", "repeat", "episode_seed", "outcome", "steps", "video"):
        require(clip[k] == str(row[k]), f"Video index mismatch for {clip['video']}")
    task = row["task"]
    seed = row["seed"]
    require(
        clip["log"] == f"logs/{task}/seed_{seed}/episodes.jsonl"
        and clip["fps"] == "50"
        and int(clip["frames"]) == row["steps"] + 1,
        f"Invalid video details for {task} seed {seed}",
    )
    require(
        row["video"] == f"videos/{task}/seed_{seed}_repeat_00_{row['outcome']}.mp4",
        "Unexpected video path",
    )


def verify_mode(mode):
    base = ROOT / mode
    configs = settings(mode)
    scores = read(base / "scores.json")
    table_scores = table(base / "scores.csv")
    episodes = table(base / "episodes.csv")
    movies = table(base / "videos/index.csv")
    require(
        len(movies) == 21
        and len(episodes) == 420
        and len(table_scores) == len(scores["tasks"]) == len(TASKS) == 7,
        f"Wrong number of rows in {mode}",
    )
    require(
        len(set(c["sha256"] for c in configs.values())) == (7 if mode == "single_task" else 1),
        f"Wrong number of models in {mode}",
    )
    total = calls = 0
    for idx, task in enumerate(TASKS):
        folder = base / "logs" / task
        receipt = read(folder / "runtime.json")
        require(
            receipt["mode"] == mode
            and receipt["task"] == task
            and receipt["environment"] == TASKS[task]["environment"]
            and all(receipt[k] == v for k, v in configs[task].items()),
            f"Runtime mismatch for {task}",
        )
        require(
            receipt["single_sample"]
            and receipt["stock_observation"]
            and receipt["history"] == "binary"
            and receipt["hand_threshold"] == 0.5
            and receipt["overlap"] == receipt["blend_len"] == 0,
            f"Unexpected policy settings for {task}",
        )
        wins = [0, 0, 0]
        falls = timeouts = chunks = 0
        for seed in range(3):
            group = folder / f"seed_{seed}"
            rows = [json.loads(s) for s in (group / "episodes.jsonl").read_text().splitlines()]
            require(len(rows) == 20, f"Incomplete log in {group}")
            with gzip.open(group / "inference.jsonl.gz", "rb") as log:
                for i, r in enumerate(rows):
                    key = episode_seed(task, seed, i)
                    label = f"{task} seed {seed} repeat {i}"
                    csv_row = episodes[60 * idx + 20 * seed + i]
                    require(
                        all(str(r[k]) == v for k, v in csv_row.items()), f"CSV mismatch for {label}"
                    )
                    require(
                        (
                            r["task"],
                            r["seed"],
                            r["repeat"],
                            r["episode_index"],
                            r["episode_seed"],
                            int(r["object_seed"]),
                        )
                        == (task, seed, i, 20 * seed + i, key, object_seed(key)),
                        f"Seed mismatch for {label}",
                    )
                    require(
                        r["outcome"] in ("success", "fall", "timeout")
                        and r["success"] == (r["outcome"] == "success")
                        and 0 < r["steps"] <= r["max_steps"] == TASKS[task]["max_steps"]
                        and r["chunks"] == (r["steps"] + 19) // 20,
                        f"Invalid outcome or step count for {label}",
                    )
                    wins[seed] += r["success"]
                    falls += r["outcome"] == "fall"
                    timeouts += r["outcome"] == "timeout"
                    chunks += r["chunks"]
                    require(bool(r["video"]) == (i == 0), f"Unexpected recording flag for {label}")
                    if i == 0:
                        verify_clip(r, movies[3 * idx + seed])
                    prev = [0.0] * 14
                    duration = 0
                    for call in range(r["chunks"]):
                        raw = log.readline()
                        require(raw, f"Truncated log for {label}")
                        event = json.loads(raw)
                        prev = verify_event(event, task, r, call, prev)
                        duration += event["wall_s"]
                    require(
                        math.isclose(duration, r["inference_seconds"], abs_tol=1e-6),
                        f"Timing mismatch for {label}",
                    )
                require(not log.readline(), f"Unexpected trailing rows in {group}")
        result = dict(
            task=task,
            seed_0=wins[0],
            seed_1=wins[1],
            seed_2=wins[2],
            successes=sum(wins),
            trials=60,
            success_rate_pct=round(100 * sum(wins) / 60, 2),
            falls=falls,
            timeouts=timeouts,
            chunks=chunks,
        )
        require(
            result == scores["tasks"][idx]
            and {k: str(v) for k, v in result.items()} == table_scores[idx],
            f"Score mismatch in {mode} for {task}",
        )
        total += sum(wins)
        calls += chunks
    require(
        scores["mode"] == mode
        and scores["successes"] == total == EXPECTED[mode]
        and scores["trials"] == 420
        and scores["success_rate_pct"] == round(100 * total / 420, 2),
        f"Overall mismatch in {mode}",
    )
    print(
        f"{mode}  |  {total}/420 ({total / 4.2:.2f}%)  |  {calls:,} inference calls  |  21 video entries",
        flush=True,
    )
    return calls


def verify(*, weights=False, videos=False):
    entries = model_files()
    verify_inventory("humanoidarena", MODES, entries, weights=weights, videos=videos)
    calls = sum(verify_mode(mode) for mode in MODES)
    require(calls == 39884, "Unexpected inference request count")
    print("HumanoidArena verification passed.", flush=True)
