"""Compare sequential and distributed runs (Distributed Systems course)."""

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from src.config import DISTRIBUTED_DIR, RUNS_DIR


def load_summaries():
    rows = [json.loads(p.read_text(encoding="utf-8")) for p in RUNS_DIR.glob("*/run_summary.json")]
    frame = pd.DataFrame(rows)
    return frame[frame["tag"] == "benchmark"]


def summarise(frame):
    for column in ("mean_total_cpu_percent", "peak_total_memory_mib"):
        if column not in frame:
            frame[column] = float("nan")

    table = frame.groupby(["mode", "workers", "planned_tasks"]).agg(
        runs=("run_id", "count"),
        wall_time_mean=("wall_time_seconds", "mean"),
        wall_time_std=("wall_time_seconds", "std"),
        throughput_mean=("throughput_tasks_per_second", "mean"),
        queue_wait_mean=("mean_queue_wait_seconds", "mean"),
        cpu_percent_mean=("mean_total_cpu_percent", "mean"),
        memory_peak_mib=("peak_total_memory_mib", "max"),
    ).reset_index()

    baseline = table[table["mode"] == "sequential"].set_index("planned_tasks")["wall_time_mean"]
    table["speedup"] = table["planned_tasks"].map(baseline) / table["wall_time_mean"]
    table["parallel_efficiency"] = table["speedup"] / table["workers"]
    return table


def plot(table, path):
    distributed = table[table["mode"] == "distributed"]
    fig, (ax_time, ax_speedup) = plt.subplots(1, 2, figsize=(11, 4.5))

    for tasks, group in distributed.groupby("planned_tasks"):
        group = group.sort_values("workers")
        ax_time.errorbar(group["workers"], group["wall_time_mean"], yerr=group["wall_time_std"],
                         marker="o", capsize=3, label=f"{tasks} tasks")
        ax_speedup.plot(group["workers"], group["speedup"], marker="o", label=f"{tasks} tasks")

    workers = sorted(distributed["workers"].unique())
    ax_speedup.plot(workers, workers, "k--", label="ideal")
    ax_time.set(xlabel="Workers", ylabel="Wall time (s)", title="Runtime", xticks=workers)
    ax_speedup.set(xlabel="Workers", ylabel="Speedup vs sequential", title="Speedup", xticks=workers)
    ax_time.legend()
    ax_speedup.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=300)
    plt.close(fig)


def main():
    table = summarise(load_summaries())
    table.to_csv(DISTRIBUTED_DIR / "scaling_summary.csv", index=False)
    plot(table, DISTRIBUTED_DIR / "scaling_comparison.png")
    print(table.round(3).to_string(index=False))
    print(f"\nSaved to {DISTRIBUTED_DIR}")


if __name__ == "__main__":
    main()