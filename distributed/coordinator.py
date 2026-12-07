"""Coordinator (Distributed Systems course): creates the tasks, publishes them
to RabbitMQ and waits until every task has a stored result."""

import argparse
import time

from distributed.rabbit import DEFAULT_QUEUE, connect, dead_queue_name, declare_queues, publish
from src.config import N_ITERATIONS
from src.run_store import count_task_results, prepare_run, summarise_run
from src.tasks import plan_tasks


def wait_for_workers(connection, channel, queue, expected, timeout=120):
    deadline = time.time() + timeout
    while time.time() < deadline:
        consumers = channel.queue_declare(queue=queue, passive=True).method.consumer_count
        if consumers >= expected:
            return
        connection.sleep(1)
    raise TimeoutError(f"Only {consumers} of {expected} workers connected.")


def wait_for_results(connection, channel, run_id, queue, total, timeout):
    deadline = time.time() + timeout
    while time.time() < deadline:
        done = count_task_results(run_id)
        dead = channel.queue_declare(queue=dead_queue_name(queue), passive=True).method.message_count
        print(f"\rCompleted {done}/{total} | dead-lettered {dead}", end="", flush=True)
        if done + dead >= total:
            break
        connection.sleep(0.5)                    # keeps the AMQP heartbeat alive, unlike time.sleep
    print()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--queue", default=DEFAULT_QUEUE)
    parser.add_argument("--workers", type=int, required=True, help="number of workers that must be connected")
    parser.add_argument("--iterations", type=int, default=N_ITERATIONS)
    parser.add_argument("--tag", default="benchmark", help="benchmark | analysis | failure")
    parser.add_argument("--timeout", type=int, default=1800)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    tasks = plan_tasks(args.iterations)
    prepare_run(args.run_id, args.overwrite)

    connection = connect()
    channel = connection.channel()
    channel.confirm_delivery()                   # the broker confirms every published task
    declare_queues(channel, args.queue)
    channel.queue_purge(args.queue)
    channel.queue_purge(dead_queue_name(args.queue))
    wait_for_workers(connection, channel, args.queue, args.workers)

    for task in tasks:
        publish(channel, args.queue, {
            "run_id": args.run_id,
            "task": task.to_dict(),
            "submitted_at": time.time(),
            "attempt": 0,
        })
    print(f"Published {len(tasks)} tasks to {args.workers} worker(s).")

    wait_for_results(connection, channel, args.run_id, args.queue, len(tasks), args.timeout)
    connection.close()

    summary = summarise_run(args.run_id, len(tasks), mode="distributed", workers=args.workers, tag=args.tag)
    print(f"Completed {summary['completed_tasks']}/{summary['planned_tasks']} | "
          f"wall time {summary['wall_time_seconds']:.1f} s | "
          f"throughput {summary['throughput_tasks_per_second']:.2f} tasks/s | "
          f"re-delivered {summary['redelivered_tasks']}")


if __name__ == "__main__":
    main()