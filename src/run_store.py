"""Reading and writing the results of an experiment run.

Layout:  results/runs/<run_id>/tasks/<task_id>.json   one file per finished task
         results/runs/<run_id>/run_summary.json       timing summary of the run

Only the standard library is used, so host-side scripts can import this module
without installing the machine-learning packages.
"""

import json
import os
import shutil
import uuid
from collections import Counter
from statistics import mean

from src.config import RUNS_DIR


def run_dir(run_id):
    return RUNS_DIR / run_id


def tasks_dir(run_id):
    return run_dir(run_id) / "tasks"


def prepare_run(run_id, overwrite=False):
    """Create an empty run folder (refuses to reuse an existing one)."""
    directory = run_dir(run_id)
    if directory.exists():
        if not overwrite:
            raise FileExistsError(f"Run '{run_id}' already exists. Use a new --run-id or --overwrite.")
        shutil.rmtree(directory)
    tasks_dir(run_id).mkdir(parents=True)
    return directory


# ------------------------------------------------------------ task results
def result_exists(run_id, task_id):
    return (tasks_dir(run_id) / f"{task_id}.json").exists()


def save_task_result(run_id, result):
    """Write a task result atomically (temp file + rename).

    The file name is the task id, so a task that is delivered twice can only
    ever produce one result file (idempotent writes).
    """
    final = tasks_dir(run_id) / f"{result['task_id']}.json"
    final.parent.mkdir(parents=True, exist_ok=True)
    temp = final.with_name(f"{final.name}.{uuid.uuid4().hex}.tmp")
    temp.write_text(json.dumps(result, indent=2), encoding="utf-8")
    os.replace(temp, final)


def load_task_results(run_id):
    files = sorted(tasks_dir(run_id).glob("*.json"))
    return [json.loads(f.read_text(encoding="utf-8")) for f in files]


def count_task_results(run_id):
    return len(list(tasks_dir(run_id).glob("*.json")))


# ------------------------------------------------------------ run summary
def save_run_summary(run_id, summary):
    path = run_dir(run_id) / "run_summary.json"
    path.write_text(json.dumps(summary, indent=2), encoding="utf-8")


def load_run_summary(run_id):
    return json.loads((run_dir(run_id) / "run_summary.json").read_text(encoding="utf-8"))


def summarise_run(run_id, planned_tasks, mode, workers, tag="benchmark"):
    """Compute and save the timing summary of a finished run."""
    results = load_task_results(run_id)
    if not results:
        raise RuntimeError(f"Run '{run_id}' has no task results.")

    wall_time = max(r["finished_at"] for r in results) - min(r["submitted_at"] for r in results)
    summary = {
        "run_id": run_id,
        "mode": mode,                     # "sequential" or "distributed"
        "tag": tag,                       # "benchmark", "analysis" or "failure"
        "workers": workers,
        "planned_tasks": planned_tasks,
        "completed_tasks": len(results),
        "completion_rate": len(results) / planned_tasks,
        "wall_time_seconds": wall_time,
        "throughput_tasks_per_second": len(results) / wall_time if wall_time > 0 else 0.0,
        "mean_task_seconds": mean(r["finished_at"] - r["started_at"] for r in results),
        "mean_queue_wait_seconds": mean(r["queue_wait_seconds"] for r in results),
        "max_queue_wait_seconds": max(r["queue_wait_seconds"] for r in results),
        "redelivered_tasks": sum(1 for r in results if r["redelivered"]),
        "tasks_per_worker": dict(Counter(r["worker_id"] for r in results)),
    }
    save_run_summary(run_id, summary)
    return summary