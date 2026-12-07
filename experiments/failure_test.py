"""Worker-failure experiment (Distributed Systems course). Run on the HOST.

Starts N workers (slowed down on purpose), publishes a run, kills one worker
with SIGKILL while tasks are in flight, and checks that the surviving workers
finish every task exactly once.
"""

import argparse
import json
import os
import subprocess
import time

from src.run_store import load_task_results, run_dir
from src.tasks import plan_tasks

COMPOSE = ["docker", "compose"]


def start_workers(count, task_delay):
    env = {**os.environ, "WORKER_TEST_DELAY_SECONDS": str(task_delay)}
    subprocess.run(COMPOSE + ["up", "-d", "--force-recreate", "--scale", f"worker={count}", "worker"],
                   check=True, env=env)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", default="failure_01")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--iterations", type=int, default=10)
    parser.add_argument("--task-delay", type=float, default=3.0, help="seconds added to every task")
    parser.add_argument("--kill-after", type=float, default=15.0, help="seconds after publishing")
    args = parser.parse_args()

    if args.workers < 2:
        raise SystemExit("Use at least 2 workers so one can survive.")

    try:
        start_workers(args.workers, args.task_delay)
        coordinator = subprocess.Popen(COMPOSE + [
            "run", "--rm", "runner", "python", "-m", "distributed.coordinator",
            "--run-id", args.run_id, "--workers", str(args.workers),
            "--iterations", str(args.iterations), "--tag", "failure", "--overwrite"])

        time.sleep(args.kill_after)
        containers = subprocess.run(COMPOSE + ["ps", "-q", "worker"], capture_output=True, text=True).stdout.split()
        victim = containers[0]
        kill_time = time.time()
        subprocess.run(["docker", "kill", victim], check=True)
        print(f"\nKilled worker container {victim[:12]}")

        coordinator.wait()
    finally:
        start_workers(args.workers, 0)           # restore normal workers for later benchmarks

    results = load_task_results(args.run_id)
    planned = len(plan_tasks(args.iterations))
    redelivered = [r for r in results if r["redelivered"]]
    report = {
        "planned_tasks": planned,
        "completed_tasks": len(results),
        "unique_task_ids": len({r["task_id"] for r in results}),
        "redelivered_tasks": len(redelivered),
        "recovery_seconds_after_kill": (max(r["finished_at"] for r in redelivered) - kill_time) if redelivered else None,
    }
    (run_dir(args.run_id) / "failure_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))

    if not redelivered:
        print("WARNING: no task was in flight when the worker died. Repeat with another --kill-after.")
    # recovery_seconds mixes the host clock and the container clock; treat it as approximate.


if __name__ == "__main__":
    main()