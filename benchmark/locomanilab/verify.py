"""Recompute LocoManiLab scores from the archived simulator logs."""

import os

from gamma_zero.artifacts import ROOT, read, require, table, verify_inventory
from .catalog import (
    MODES,
    SUITES,
    model_files,
    resolve_sonic_policy,
    tasks_for_suite,
    verify_sonic_controller,
)


def verify_episode(key, event, row, clip, log):
    suite, task, episode = key
    label = f"{suite}/{task} episode {episode}"
    require(
        event["episode"] == episode
        and event["success"] == int(row["success"])
        and event["genuine"] == int(row["genuine"])
        and event["steps"] == int(row["steps"])
        and event["seconds"] == float(row["seconds"])
        and event["jitter_seed"] == int(row["jitter_seed"])
        and event["initial_state"]["sha256"] == row["initial_state_sha256"],
        f"Episode log mismatch for {label}",
    )
    require(
        clip["log"] == log
        and clip["video"] == row["video"]
        and clip["outcome"] == ("success" if event["success"] else "timeout"),
        f"Recording index mismatch for {label}",
    )


def indexed(rows):
    by_id = {(r["suite"], r["task"], int(r["episode"])): r for r in rows}
    require(len(by_id) == len(rows), "Duplicate LocoManiLab episode")
    return by_id


def verify_mode(mode):
    base = ROOT / mode
    episodes = indexed(table(base / "episodes.csv"))
    movies = indexed(table(base / "videos/index.csv"))
    require(episodes.keys() == movies.keys(), f"Recording coverage mismatch for {mode}")
    scores = read(base / "scores.json")
    require(scores["mode"] == mode, f"Wrong archive for {mode}")
    require(
        table(base / "scores.csv") == [{k: str(v) for k, v in r.items()} for r in scores["tasks"]],
        f"CSV and JSON scores disagree in {mode}",
    )
    by_task = {(r["suite"], r["task"]): r for r in scores["tasks"]}
    require(len(by_task) == len(scores["tasks"]), f"Duplicate task in {mode}")
    rates = {"standard": [], "dr": []}
    count = len(episodes)
    for suite in SUITES:
        group = []
        for task, dr in tasks_for_suite(mode, suite):
            name = task["name"]
            label = f"{mode}/{suite}/{name}"
            log = f"logs/suites/{suite}/{name}/results.json"
            data = read(base / log)
            events = data["results"]
            trials = len(events)
            require(
                data["env"] == task["env"]
                and data["scene_id"] == task["scene_id"]
                and trials == data["episodes"] == task["episodes"]
                and data["errors"] == 0,
                f"Simulator protocol mismatch for {label}",
            )
            for i, event in enumerate(events, start=1):
                key = (suite, name, i)
                require(key in episodes, f"Missing {label} episode {i}")
                row = episodes.pop(key)
                require(int(row["scene_id"]) == task["scene_id"], f"Scene mismatch for {label}")
                verify_episode(key, event, row, movies[key], log)
            successes = sum(e["success"] for e in events)
            genuine = sum(e["genuine"] for e in events)
            require(
                data["success"] == successes and data["genuine"] == genuine,
                f"Incorrect log totals for {label}",
            )
            rate = 100 * successes / trials
            result = dict(
                suite=suite,
                split=task["split"],
                dr=dr or "",
                task=name,
                env=task["env"],
                scene_id=task["scene_id"],
                successes=successes,
                genuine=genuine,
                trials=trials,
                errors=0,
                success_rate_pct=round(rate, 2),
                videos=trials,
            )
            require(by_task.pop((suite, name), None) == result, f"Incorrect scores for {label}")
            group.append(result)
            rates["dr" if dr else "standard"].append(rate)
        mean = sum(100 * r["successes"] / r["trials"] for r in group) / len(group)
        summary = dict(
            num_tasks=len(group),
            successes=sum(r["successes"] for r in group),
            genuine=sum(r["genuine"] for r in group),
            trials=sum(r["trials"] for r in group),
        )
        snapshot = read(base / "logs/suites" / suite / "summary.json")
        require(
            scores["suites"][suite] == dict(summary, mean_success_rate_pct=round(mean, 2))
            and all(snapshot.get(k) == v for k, v in summary.items())
            and snapshot["mean_success_rate_pct"] == round(mean, 4),
            f"Incorrect summary for {mode}/{suite}",
        )
    require(not by_task and not episodes, f"Unexpected task or episode in {mode}")
    require(set(scores["suites"]) == set(SUITES), f"Unexpected suites in {mode}")
    for part, field in (("standard", "standard_tasks"), ("dr", "dr_task_runs")):
        values = rates[part]
        require(
            len(values) == scores[field]
            and round(sum(values) / len(values), 2) == scores[f"{part}_mean_success_rate_pct"],
            f"Incorrect task mean for {mode}/{part}",
        )
    print(
        f"{mode}  |  {count:,} episodes  |  standard {scores['standard_mean_success_rate_pct']:.2f}%"
        f"  |  DR {scores['dr_mean_success_rate_pct']:.2f}%",
        flush=True,
    )


def verify(*, weights=False, videos=False):
    verify_inventory("locomanilab", MODES, model_files(), weights=weights, videos=videos)
    for mode in MODES:
        verify_mode(mode)
    lml_root = os.environ.get("LOCOMANILAB_ROOT")
    sonic = resolve_sonic_policy(None, lml_root)
    if sonic is not None and sonic.is_file():
        verify_sonic_controller(sonic)
        print(f"SONIC v1.1 controller  |  {sonic} verified", flush=True)
    elif lml_root:
        raise ValueError(f"Missing SONIC v1.1 policy.yaml in LOCOMANILAB_ROOT ({lml_root})")
    print("LocoManiLab verification passed.", flush=True)
