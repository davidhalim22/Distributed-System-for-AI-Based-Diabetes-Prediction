"""Scaling benchmark (Distributed Systems course). Run on the HOST; it drives Docker.

For every workload it runs the sequential baseline and the distributed system
with 1, 2 and 4 workers, several times, and samples CPU and memory.
"""

import argparse
import re
import subprocess
import threading

from src.run_store import load_run_summary, save_run_summary

COMPOSE = ["docker", "compose"]
UNIT_IN_MIB = {"B": 1 / 1024**2, "KiB": 1 / 1024, "MiB": 1.0, "GiB": 1024.0}


def to_mib(text):
    value, unit = re.match(r"([\d.]+)\s*([A-Za-z]+)", text).groups()
    return float(value) * UNIT_IN_MIB.get(unit, 0.0)


class DockerStatsSampler:
    """Samples `docker stats` for worker and runner containers in the background."""

    def __init__(self, name_parts=("worker", "runner")):
        self.name_parts = name_parts
        self.cpu, self.memory = [], []
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, daemon=True)

    def start(self):
        self._thread.start()

    def stop(self):
        self._stop.set()
        self._thread.join()
        return {
            "mean_total_cpu_percent": sum(self.cpu) / len(self.cpu) if self.cpu else None,
            "peak_total_memory_mib": max(self.memory) if self.memory else None,
        }

    def _loop(self):
        fmt = "{{.Name}}|{{.CPUPerc}}|{{.MemUsage}}"
        while not self._stop.is_set():
            output = subprocess.run(["docker", "stats", "--no-stream", "--format", fmt],
                                    capture_output=True, text=True).stdout
            cpu = memory = 0.0
            for line in output.splitlines():
                name, cpu_text, memory_text = line.split("|")
                if any(part in name for part in self.name_parts):
                    cpu += float(cpu_text.strip("%"))
                    memory += to_mib(memory_text.split("/")[0].strip())
            if cpu or memory:
                self.cpu.append(cpu)
                self.memory.append(memory)


def run_in_runner(command):
    subprocess.run(COMPOSE + ["run", "--rm", "runner"] + command, check=True)


def measured_run(run_id, command):
    sampler = DockerStatsSampler()
    sampler.start()
    try:
        run_in_runner(command)
    finally:
        usage = sampler.stop()
    summary = load_run_summary(run_id)
    summary.update(usage)
    save_run_summary(run_id, summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, nargs="+", default=[1, 2, 4])
    parser.add_argument("--iterations", type=int, nargs="+", default=[3, 10, 50], help="3 models x N tasks each")
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()

    # 1) Sequential baseline, in the same Docker image as the workers.
    for n in args.iterations:
        for rep in range(args.repeats):
            run_id = f"seq_i{n}_r{rep}"
            measured_run(run_id, ["python", "-m", "experiments.run_sequential",
                                  "--run-id", run_id, "--iterations", str(n), "--overwrite"])

    # 2) Distributed runs: scale the workers once, then run every workload.
    for w in args.workers:
        subprocess.run(COMPOSE + ["up", "-d", "--scale", f"worker={w}", "worker"], check=True)
        for n in args.iterations:
            for rep in range(args.repeats):
                run_id = f"dist_w{w}_i{n}_r{rep}"
                measured_run(run_id, ["python", "-m", "distributed.coordinator",
                                      "--run-id", run_id, "--workers", str(w),
                                      "--iterations", str(n), "--overwrite"])

    subprocess.run(COMPOSE + ["stop", "worker"], check=True)
    print("Benchmark finished. Next: python -m experiments.compare_runs")


if __name__ == "__main__":
    main()