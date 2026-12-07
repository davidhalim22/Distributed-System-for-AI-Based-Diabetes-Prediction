"""Queue worker (Distributed Systems course).

Takes one task at a time from RabbitMQ, runs it, stores the result and only
THEN acknowledges the message. If the worker dies before the acknowledgement,
RabbitMQ re-delivers the task to another worker (at-least-once delivery).
Results are written idempotently, so a duplicate delivery changes nothing.
"""

import argparse
import logging
import json
import os
import socket
import time

from distributed.rabbit import DEFAULT_QUEUE, connect, declare_queues, publish
from src.task_runner import process_task, warm_up
from src.tasks import Task

MAX_ATTEMPTS = 3                                                   # failed tasks are retried, then dead-lettered
TEST_DELAY_SECONDS = float(os.getenv("WORKER_TEST_DELAY_SECONDS", "0"))   # only used by the failure test
WORKER_ID = socket.gethostname()                                   # = container id inside Docker

log = logging.getLogger("worker")


def make_callback(queue):
    def on_message(channel, method, properties, body):
        message = json.loads(body)
        task = Task.from_dict(message["task"])
        attempt = message.get("attempt", 0)

        try:
            if TEST_DELAY_SECONDS:
                time.sleep(TEST_DELAY_SECONDS)
            stored = process_task(
                task,
                message["run_id"],
                worker_id=WORKER_ID,
                submitted_at=message["submitted_at"],
                redelivered=method.redelivered,
            )
            log.info("%s %s", task.task_id, "done" if stored else "duplicate, skipped")
            channel.basic_ack(method.delivery_tag)

        except Exception:
            log.exception("Task %s failed (attempt %d/%d)", task.task_id, attempt + 1, MAX_ATTEMPTS)
            if attempt + 1 < MAX_ATTEMPTS:
                publish(channel, queue, {**message, "attempt": attempt + 1})
                channel.basic_ack(method.delivery_tag)
            else:
                channel.basic_nack(method.delivery_tag, requeue=False)   # -> dead-letter queue

    return on_message


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--queue", default=DEFAULT_QUEUE)
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")

    warm_up()                                    # load the dataset before accepting work
    connection = connect()
    channel = connection.channel()
    declare_queues(channel, args.queue)
    channel.basic_qos(prefetch_count=1)          # one unacknowledged task per worker
    channel.basic_consume(queue=args.queue, on_message_callback=make_callback(args.queue))

    log.info("Worker %s ready on queue '%s'", WORKER_ID, args.queue)
    try:
        channel.start_consuming()
    except KeyboardInterrupt:
        channel.stop_consuming()
    finally:
        connection.close()


if __name__ == "__main__":
    main()