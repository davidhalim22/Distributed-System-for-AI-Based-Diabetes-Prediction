"""Distributed Systems: scaling results, worker timeline, failure test and live queue."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import altair as alt
import pandas as pd
import streamlit as st

from app import services, ui

ui.page_setup("Distributed Systems: Scaling and Fault Tolerance", "Distributed Systems")

scaling_tab, run_tab, failure_tab, queue_tab = st.tabs(["Scaling", "Run details", "Fault tolerance", "Live queue"])

with scaling_tab:
    scaling = services.load_scaling()
    if scaling is None:
        st.info("No benchmark yet. Run `python run_all.py distributed`.")
    else:
        distributed = scaling[scaling["mode"] == "distributed"]
        left, right = st.columns(2)
        with left:
            st.subheader("Wall time")
            st.altair_chart(alt.Chart(distributed).mark_line(point=True).encode(
                x=alt.X("workers:O", title="Workers"), y=alt.Y("wall_time_mean:Q", title="Seconds"),
                color=alt.Color("planned_tasks:N", title="Tasks")))
        with right:
            st.subheader("Speedup vs sequential")
            st.altair_chart(alt.Chart(distributed).mark_line(point=True).encode(
                x=alt.X("workers:O", title="Workers"), y=alt.Y("speedup:Q", title="Speedup"),
                color=alt.Color("planned_tasks:N", title="Tasks")))
        st.dataframe(scaling.round(3), hide_index=True)
        st.caption("Speedup = sequential wall time / distributed wall time. A value below 1 means the queue and "
                   "container overhead outweighed the gain from extra workers for that workload.")


def show_run_details():
    runs = services.list_runs()
    if runs.empty:
        st.info("No runs yet.")
        return

    run_id = st.selectbox("Run", list(runs["run_id"]))
    summary = services.run_summary(run_id)
    completed, wall, throughput, wait = st.columns(4)
    completed.metric("Tasks completed", f"{summary['completed_tasks']}/{summary['planned_tasks']}")
    wall.metric("Wall time (s)", f"{summary['wall_time_seconds']:.1f}")
    throughput.metric("Tasks per second", f"{summary['throughput_tasks_per_second']:.2f}")
    wait.metric("Mean queue wait (s)", f"{summary['mean_queue_wait_seconds']:.2f}")

    workers = pd.DataFrame(list(summary["tasks_per_worker"].items()), columns=["worker", "tasks"])
    st.subheader("Tasks per worker")
    st.bar_chart(workers.set_index("worker"))

    timeline = services.task_timeline(run_id)
    if not timeline.empty:
        st.subheader("Task timeline")
        st.altair_chart(alt.Chart(timeline).mark_bar().encode(
            x=alt.X("start:Q", title="Seconds since submission"), x2="end:Q",
            y=alt.Y("worker:N", title=None), color=alt.Color("redelivered:N", title="Re-delivered")))


with run_tab:
    show_run_details()

with failure_tab:
    reports = services.load_failure_reports()
    if not reports:
        st.info("No failure test yet. Run `python -m experiments.failure_test` or `python run_all.py distributed`.")
    for report in reports:
        st.subheader(report["run_id"])
        planned, completed, unique, redelivered = st.columns(4)
        planned.metric("Planned", report["planned_tasks"])
        completed.metric("Completed", report["completed_tasks"])
        unique.metric("Unique results", report["unique_task_ids"])
        redelivered.metric("Re-delivered", report["redelivered_tasks"])
        all_done = report["completed_tasks"] == report["planned_tasks"] == report["unique_task_ids"]
        if all_done and report["redelivered_tasks"] > 0:
            st.success("A task was re-delivered after the worker died, and every task still finished exactly once "
                       "in the result store.")
        elif all_done:
            st.warning("Every task finished, but none was re-delivered: the killed worker had no task in flight. "
                       "Repeat the test with another --kill-after before claiming fault tolerance.")
        else:
            st.warning("Not every task finished, or a result is duplicated. "
                       "Check the run before claiming fault tolerance.")
        if report.get("recovery_seconds_after_kill") is not None:
            st.caption(f"Approximate recovery time after the kill: {report['recovery_seconds_after_kill']:.1f} s "
                       "(host clock vs container clock).")

with queue_tab:
    st.write("Reads the RabbitMQ management API on localhost:15672 (start RabbitMQ with `docker compose up -d rabbitmq`).")
    queue = st.text_input("Queue name", value="diabetes_tasks")
    if st.button("Check queue now"):
        status = services.rabbitmq_status(queue)
        if status["ok"]:
            ready, unacknowledged, consumers = st.columns(3)
            ready.metric("Waiting", status["ready"])
            unacknowledged.metric("Being processed", status["unacknowledged"])
            consumers.metric("Connected workers", status["consumers"])
        else:
            st.warning(f"Could not reach RabbitMQ: {status['error']}")