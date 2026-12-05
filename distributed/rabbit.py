"""RabbitMQ helpers shared by the coordinator and the workers."""

import json
import os

import pika

DEFAULT_QUEUE = os.getenv("TASK_QUEUE", "diabetes_tasks")


def connect():
    url = os.getenv("AMQP_URL", "amqp://guest:guest@localhost:5672/%2F")
    parameters = pika.URLParameters(url)
    parameters.heartbeat = 600                  # tasks block the connection thread while they run
    parameters.blocked_connection_timeout = 300
    return pika.BlockingConnection(parameters)


def dead_queue_name(queue):
    return f"{queue}.dead"


def declare_queues(channel, queue):
    """Durable task queue plus a dead-letter queue for tasks that keep failing."""
    dead_exchange = f"{queue}.dlx"
    channel.exchange_declare(exchange=dead_exchange, exchange_type="direct", durable=True)
    channel.queue_declare(queue=dead_queue_name(queue), durable=True)
    channel.queue_bind(queue=dead_queue_name(queue), exchange=dead_exchange, routing_key=queue)
    channel.queue_declare(
        queue=queue,
        durable=True,
        arguments={"x-dead-letter-exchange": dead_exchange, "x-dead-letter-routing-key": queue},
    )


def publish(channel, queue, payload):
    """Publish a persistent JSON message to the task queue."""
    channel.basic_publish(
        exchange="",
        routing_key=queue,
        body=json.dumps(payload).encode("utf-8"),
        properties=pika.BasicProperties(content_type="application/json", delivery_mode=pika.DeliveryMode.Persistent),
    )