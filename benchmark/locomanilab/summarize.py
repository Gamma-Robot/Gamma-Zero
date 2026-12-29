"""Summarize gamma-zero LocoManiLab evaluation results.

Reads either the archived release layout
(``<ROOT>/{atomic,compositional}/logs/suites/<suite>/<task>/results.json``)
or a fresh evaluation directory produced by ``run_eval.py``
(``<run>/<suite>/<task>/results.json`` or ``<run>/<mode>/<suite>/<task>/results.json``)
and reproduces the official 234-task benchmark table and the three-level domain
randomization (DR) table.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

if __name__ == "__main__":
    import sys

    root = Path(__file__).resolve().parents[2]
    sys.path[:0] = [str(root / "src"), str(root)]

from gamma_zero.artifacts import ROOT
from benchmark.locomanilab.catalog import (
    DR_LEVELS,
    DR_SUITES,
    MODES,
    SPLIT_SUITES,
    SUITES,
    tasks_for_suite,
)

SPLIT_LABELS = {
    "seen": "Seen",
    "unseen_task": "Unseen task",
    "unseen_scene": "Unseen scene",
    "overall": "Overall",
}
DR_LABELS = {
    "mild": "Low (`dr_mild`)",
    "standard": "Mid (`dr_standard`)",
    "stress": "High (`dr_stress`)",
    "average": "DR Avg",
}


def _catalog_task_names(mode: str, suite_id: str) -> list[str]:
    return [task["name"] for task, _ in tasks_for_suite(mode, suite_id)]


def _parse_results(path: Path) -> dict:
    """Extract success outcomes from one sim_client ``results.json``."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"Invalid results file (expected an object): {path}")
    episodes = data.get("results")
    if isinstance(episodes, list) and episodes:
        evaluated = len(episodes)
        success = sum(1 for row in episodes if isinstance(row, dict) and bool(row.get("success")))
        genuine = sum(1 for row in episodes if isinstance(row, dict) and bool(row.get("genuine")))
        errors = sum(1 for row in episodes if isinstance(row, dict) and bool(row.get("error")))
    else:
        evaluated = int(data.get("episodes") or 0)
        success = int(data.get("success") or 0)
        genuine = int(data.get("genuine") or 0)
        errors = int(data.get("errors") or 0)
    if evaluated < 0:
        evaluated = 0
    return {
        "success": success,
        "evaluated": evaluated,
        "genuine": genuine,
        "errors": errors,
    }


def _rate_of(task_row: dict) -> float | None:
    evaluated = int(task_row.get("evaluated") or 0)
    if evaluated <= 0:
        return None
    return 100.0 * float(task_row.get("success") or 0) / float(evaluated)


def _mean(values) -> float | None:
    vals = [float(v) for v in values if v is not None]
    return sum(vals) / len(vals) if vals else None


def _round(value: float | None) -> float | None:
    return None if value is None else round(float(value), 2)


def summarize_suite(mode: str, suite_id: str, suite_dir, expected_tasks=None) -> dict:
    """Summarize one suite directory containing ``<task>/results.json`` files."""
    suite_dir = Path(suite_dir)
    if expected_tasks is not None:
        expected = [str(x) for x in expected_tasks]
    else:
        expected = _catalog_task_names(mode, suite_id)

    discovered: list[str] = []
    if suite_dir.is_dir():
        discovered = sorted(
            p.name for p in suite_dir.iterdir() if p.is_dir() and (p / "results.json").is_file()
        )

    order: list[str] = []
    if expected:
        order = list(expected)
        for name in discovered:
            if name not in order:
                order.append(name)
    else:
        order = discovered

    tasks: list[dict] = []
    missing: list[str] = []
    for name in order:
        rpath = suite_dir / name / "results.json"
        if not rpath.is_file():
            missing.append(name)
            continue
        try:
            rec = _parse_results(rpath)
        except (OSError, ValueError):
            missing.append(name)
            continue
        rec["task"] = name
        rate = _rate_of(rec)
        rec["rate_pct"] = _round(rate) if rate is not None else 0.0
        tasks.append(rec)

    rates = [_rate_of(t) for t in tasks]
    mean_rate = _mean(rates)
    present = bool(tasks)
    if expected:
        complete = not missing
    else:
        complete = present and not missing
    return {
        "mode": mode,
        "suite": suite_id,
        "present": present,
        "complete": complete,
        "task_count": len(tasks),
        "expected_task_count": len(order),
        "missing": missing,
        "successes": sum(int(t["success"]) for t in tasks),
        "episodes": sum(int(t["evaluated"]) for t in tasks),
        "mean_pct": _round(mean_rate),
        "tasks": tasks,
    }


def _suite_rates(suite_summary: dict) -> list[float]:
    return [r for r in (_rate_of(t) for t in suite_summary.get("tasks", [])) if r is not None]


def _suite_raw_mean(suite_summary: dict | None) -> float | None:
    if not suite_summary:
        return None
    return _mean(_suite_rates(suite_summary))


def _mode_row(per_mode_rates: dict[str, list[float]]) -> dict:
    """Build one table row with per-mode cells and an overall cell."""
    cells: dict[str, dict | None] = {}
    pooled: list[float] = []
    for mode in MODES:
        rates = per_mode_rates.get(mode) or []
        if rates:
            cells[mode] = {"tasks": len(rates), "pct": _round(_mean(rates))}
            pooled.extend(rates)
        else:
            cells[mode] = None
    overall = {"tasks": len(pooled), "pct": _round(_mean(pooled))} if pooled else None
    return {
        "tasks": len(pooled),
        "atomic": cells["atomic"],
        "compositional": cells["compositional"],
        "overall": overall,
    }


def _build_mode_block(mode: str, suites: dict[str, dict]) -> dict:
    main_rows = {}
    for split in SPLIT_SUITES:
        main_rows[split] = _mode_row({mode: _suite_rates(suites[split])})
    all_rates: list[float] = []
    for split in SPLIT_SUITES:
        all_rates.extend(_suite_rates(suites[split]))
    main_rows["overall"] = _mode_row({mode: all_rates})

    dr_rows = {}
    suite_means: list[float | None] = []
    for level in DR_LEVELS:
        summary = suites[DR_SUITES[level]]
        rates = _suite_rates(summary)
        dr_rows[level] = _mode_row({mode: rates})
        suite_means.append(_suite_raw_mean(summary))
    present_means = [m for m in suite_means if m is not None]
    dr_task_count = sum(len(_suite_rates(suites[DR_SUITES[level]])) for level in DR_LEVELS)
    avg_cell = (
        {"tasks": dr_task_count, "pct": _round(_mean(present_means))} if present_means else None
    )
    dr_rows["average"] = {
        "tasks": dr_task_count,
        "atomic": avg_cell if mode == "atomic" else None,
        "compositional": avg_cell if mode == "compositional" else None,
        "overall": avg_cell,
    }
    return {"mode": mode, "suites": suites, "main": main_rows, "dr": dr_rows}


def summarize_mode(mode: str, suites_dir) -> dict:
    """Summarize every suite of one mode under a directory of suite folders."""
    suites_dir = Path(suites_dir)
    suites = {
        suite_id: summarize_suite(mode, suite_id, suites_dir / suite_id) for suite_id in SUITES
    }
    return _build_mode_block(mode, suites)


def _mode_owns_suites_dir(candidate: Path, mode: str) -> bool | None:
    """True/False when the catalog identifies the tasks, None when unknown."""
    checked = False
    for suite_id in SUITES:
        suite_dir = candidate / suite_id
        if not suite_dir.is_dir():
            continue
        expected_set = set(_catalog_task_names(mode, suite_id))
        for child in suite_dir.iterdir():
            if child.is_dir() and (child / "results.json").is_file():
                checked = True
                if child.name not in expected_set:
                    return False
    return True if checked else None


def _resolve_suites_dir(base: Path, mode: str) -> Path | None:
    candidates = [
        base / mode / "logs" / "suites",
        base / "logs" / "suites",
        base / mode,
        base,
    ]
    existing = [c for c in candidates if c.is_dir() and any((c / s).is_dir() for s in SUITES)]
    for candidate in existing:
        if mode in candidate.relative_to(base).parts:
            return candidate
    if base.name in MODES and base.name != mode:
        return None
    for candidate in existing:
        if base.name == mode or base.name.endswith("_" + mode):
            return candidate
        other_markers = tuple("_" + m for m in MODES if m != mode)
        if base.name.endswith(other_markers):
            return None
        if _mode_owns_suites_dir(candidate, mode) is not False:
            return candidate
    return None


def summarize_combined(base, modes=MODES) -> dict:
    """Compute the official 234-task table and DR table from a release or run directory."""
    base = Path(base)
    mode_blocks: dict[str, dict | None] = {}
    for mode in modes:
        suites_dir = _resolve_suites_dir(base, mode)
        if suites_dir is None:
            mode_blocks[mode] = None
            continue
        mode_blocks[mode] = summarize_mode(mode, suites_dir)

    present_modes = [m for m in modes if mode_blocks.get(m) is not None]

    main_table: dict[str, dict] = {}
    for split in SPLIT_SUITES:
        per_mode = {
            mode: _suite_rates(mode_blocks[mode]["suites"][split]) for mode in present_modes
        }
        main_table[split] = _mode_row(per_mode)
    overall_per_mode = {}
    for mode in present_modes:
        pooled: list[float] = []
        for split in SPLIT_SUITES:
            pooled.extend(_suite_rates(mode_blocks[mode]["suites"][split]))
        overall_per_mode[mode] = pooled
    main_table["overall"] = _mode_row(overall_per_mode)

    dr_table: dict[str, dict] = {}
    for level in DR_LEVELS:
        per_mode = {
            mode: _suite_rates(mode_blocks[mode]["suites"][DR_SUITES[level]])
            for mode in present_modes
        }
        dr_table[level] = _mode_row(per_mode)

    per_mode_avg: dict[str, dict | None] = {}
    per_mode_tasks: dict[str, int] = {}
    all_suite_means: list[float] = []
    all_dr_tasks = 0
    for mode in MODES:
        block = mode_blocks.get(mode)
        if block is None:
            per_mode_avg[mode] = None
            per_mode_tasks[mode] = 0
            continue
        means = [_suite_raw_mean(block["suites"][DR_SUITES[level]]) for level in DR_LEVELS]
        clean = [m for m in means if m is not None]
        all_suite_means.extend(clean)
        tasks_n = sum(len(_suite_rates(block["suites"][DR_SUITES[level]])) for level in DR_LEVELS)
        per_mode_tasks[mode] = tasks_n
        all_dr_tasks += tasks_n
        per_mode_avg[mode] = (
            {
                "tasks": tasks_n,
                "pct": _round(_mean(clean)) if clean else None,
            }
            if clean
            else None
        )

    overall_dr_pct = _round(_mean(all_suite_means))
    dr_table["average"] = {
        "tasks": all_dr_tasks,
        "atomic": per_mode_avg.get("atomic"),
        "compositional": per_mode_avg.get("compositional"),
        "overall": {
            "tasks": sum(per_mode_tasks.values()),
            "pct": overall_dr_pct,
        }
        if overall_dr_pct is not None
        else None,
    }

    warnings: list[str] = []
    for mode in present_modes:
        block = mode_blocks[mode]
        for suite_id, summary in block["suites"].items():
            if summary.get("missing"):
                warnings.append(
                    f"{mode}/{suite_id}: {len(summary['missing'])} task(s) missing results"
                )

    return {
        "modes": mode_blocks,
        "main": main_table,
        "dr": dr_table,
        "warnings": warnings,
    }


def _fmt_pct(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.2f}%"


def _cell(row: dict | None, key: str) -> str:
    if not row:
        return "n/a"
    if key == "overall":
        cell = row.get("overall")
    else:
        cell = row.get(key)
    return _fmt_pct(cell["pct"]) if cell else "n/a"


def _tasks_cell(row: dict | None) -> str:
    if not row:
        return "0"
    return str(row.get("tasks", 0))


def format_markdown(combined: dict) -> str:
    """Render the official benchmark and DR tables as Markdown."""
    lines: list[str] = []
    lines.append("## Official benchmark (234 tasks)")
    lines.append("")
    lines.append(
        "Unweighted mean of per-task success rates (`success / evaluated`). "
        "Seen: 100 tasks (50 atomic + 50 compositional); "
        "unseen task: 123 (46 + 77); unseen scene: 11 (6 + 5); overall: 234."
    )
    lines.append("")
    lines.append("| Split | Tasks | Atomic | Compositional | Overall |")
    lines.append("| --- | ---: | ---: | ---: | ---: |")
    for key in (*SPLIT_SUITES, "overall"):
        row = combined["main"].get(key)
        label = SPLIT_LABELS.get(key, key)
        if key == "overall":
            label = f"**{label}**"
            lines.append(
                f"| {label} | **{_tasks_cell(row)}** | **{_cell(row, 'atomic')}** | "
                f"**{_cell(row, 'compositional')}** | **{_cell(row, 'overall')}** |"
            )
        else:
            lines.append(
                f"| {label} | {_tasks_cell(row)} | {_cell(row, 'atomic')} | "
                f"{_cell(row, 'compositional')} | {_cell(row, 'overall')} |"
            )
    lines.append("")
    lines.append("## Domain randomization (100 seen tasks x 3 levels)")
    lines.append("")
    lines.append(
        "Per-task success rate under mild, standard and stress randomization. "
        "DR Avg is the unweighted mean across suite means."
    )
    lines.append("")
    lines.append("| Level | Tasks | Atomic | Compositional | Overall |")
    lines.append("| --- | ---: | ---: | ---: | ---: |")
    for key in (*DR_LEVELS, "average"):
        row = combined["dr"].get(key)
        label = DR_LABELS.get(key, key)
        if key == "average":
            lines.append(
                f"| **{label}** | **{_tasks_cell(row)}** | **{_cell(row, 'atomic')}** | "
                f"**{_cell(row, 'compositional')}** | **{_cell(row, 'overall')}** |"
            )
        else:
            lines.append(
                f"| {label} | {_tasks_cell(row)} | {_cell(row, 'atomic')} | "
                f"{_cell(row, 'compositional')} | {_cell(row, 'overall')} |"
            )
    warnings = combined.get("warnings") or []
    if warnings:
        lines.append("")
        lines.append("Notes:")
        for item in warnings:
            lines.append(f"- {item}")
    return "\n".join(lines)


def report(base: Path, as_json: bool = False) -> int:
    combined = summarize_combined(base)
    if as_json:
        print(json.dumps(combined, indent=2, allow_nan=False))
    else:
        print(format_markdown(combined))
    return 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Summarize gamma-zero LocoManiLab results")
    parser.add_argument(
        "--run-dir",
        help="Evaluation output directory (default: release root)",
    )
    parser.add_argument("--json", action="store_true", help="Print JSON instead of Markdown")
    args = parser.parse_args(argv)
    base = Path(args.run_dir).expanduser().resolve() if args.run_dir else ROOT
    return report(base, args.json)


if __name__ == "__main__":
    raise SystemExit(main())
