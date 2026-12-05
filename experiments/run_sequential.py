"""Sequential (synchronous) baseline: runs all tasks one after another in one process."""

import os

# One thread per process, so the comparison with the workers is fair.
for _variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_variable, "1")

import argparse
import time

from src.config import N_ITERATIONS
from src.run_store import prepare_run, summarise_run
from src.task_runner import process_task, warm_up
from src.tasks import plan_tasks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--iterations", type=int, default=N_ITERATIONS)
    parser.add_argument("--tag", default="benchmark", help="benchmark | analysis | failure")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    tasks = plan_tasks(args.iterations)
    prepare_run(args.run_id, args.overwrite)
    warm_up()                                    # load the dataset before the clock starts

    submitted_at = time.time()                   # every task is "submitted" at once, like the coordinator does
    for number, task in enumerate(tasks, start=1):
        process_task(task, args.run_id, worker_id="sequential", submitted_at=submitted_at)
        print(f"\r[{number}/{len(tasks)}] {task.task_id}", end="", flush=True)
    print()

    summary = summarise_run(args.run_id, len(tasks), mode="sequential", workers=1, tag=args.tag)
    print(f"Wall time: {summary['wall_time_seconds']:.1f} s | "
          f"throughput: {summary['throughput_tasks_per_second']:.2f} tasks/s")


if __name__ == "__main__":
    main()