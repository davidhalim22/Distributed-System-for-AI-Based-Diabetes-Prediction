"""One-command runner for the whole project.

    python run_all.py smoke          # 3-iteration check of the AI pipeline (about a minute)
    python run_all.py ai             # full 50-iteration run + analysis + statistics
    python run_all.py biology        # differential expression, pathways, evidence table
    python run_all.py distributed    # Docker smoke test, benchmark, comparison, failure test
    python run_all.py all            # smoke -> ai -> biology -> distributed

Add --dry-run to print the commands without running them.
Run it from anywhere; it always works from the project root.
"""

import argparse
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATASET = ROOT / "data" / "processed" / "GSE38642_final.csv"


@dataclass
class Step:
    title: str
    command: list
    optional: bool = False        # an optional step may fail without stopping the run


def module(name, *args):
    return [sys.executable, "-m", name, *args]


def docker(*args):
    return ["docker", *args]


def run_exists(run_id):
    return any((ROOT / "results" / "runs" / run_id / "tasks").glob("*.json"))


# ------------------------------------------------------------------ checks
def check_dataset(args):
    if not DATASET.exists():
        return f"Dataset not found: {DATASET}"


def check_run_exists(args):
    error = check_dataset(args)
    if error:
        return error
    if not run_exists(args.run_id):
        return f"Run '{args.run_id}' not found. Run:  python run_all.py ai"


def check_docker(args):
    error = check_dataset(args)
    if error:
        return error
    try:
        result = subprocess.run(docker("info"), capture_output=True)
    except FileNotFoundError:
        return "Docker is not installed or not on PATH."
    if result.returncode != 0:
        return "Docker is not running. Start Docker Desktop and wait until it is ready."


# ------------------------------------------------------------------- stages
def smoke_steps(args):
    return [
        Step("Smoke run: 3 iterations (9 tasks)",
             module("experiments.run_sequential", "--run-id", "smoke", "--iterations", "3",
                    "--tag", "analysis", "--overwrite")),
        Step("Analyse smoke run", module("experiments.analyze_stability", "--run-id", "smoke")),
    ]


def ai_steps(args):
    steps = []
    if run_exists(args.run_id) and not args.overwrite:
        print(f"Note: run '{args.run_id}' already exists and is reused. Add --overwrite to run it again.")
    else:
        steps.append(Step(f"Run {args.iterations} iterations ({args.iterations * 3} tasks)",
                          module("experiments.run_sequential", "--run-id", args.run_id,
                                 "--iterations", str(args.iterations), "--tag", "analysis", "--overwrite")))
    steps += [
        Step("Stability analysis (Jaccard, selection frequency)",
             module("experiments.analyze_stability", "--run-id", args.run_id)),
        Step("Statistical tests", module("experiments.statistical_tests", "--run-id", args.run_id)),
    ]
    return steps


def biology_steps(args):
    steps = [Step("Differential expression", module("biology.differential_expression"))]
    if not args.skip_pathway:
        steps += [
            Step("Pathway enrichment (expression genes, needs internet)",
                 module("biology.pathway_enrichment", "--source", "expression"), optional=True),
            Step("Pathway enrichment (SHAP-consistent genes, needs internet)",
                 module("biology.pathway_enrichment", "--source", "shap", "--run-id", args.run_id), optional=True),
        ]
    steps.append(Step("Gene evidence table", module("biology.gene_evidence_table", "--run-id", args.run_id)))
    return steps


def distributed_steps(args):
    benchmark_options = ["--repeats", "1", "--iterations", "3", "10"] if args.quick else []
    return [
        Step("Build Docker image", docker("compose", "build")),
        Step("Start 2 workers", docker("compose", "up", "-d", "--scale", "worker=2", "worker")),
        Step("Distributed smoke test (2 iterations)",
             docker("compose", "run", "--rm", "runner", "python", "-m", "distributed.coordinator",
                    "--run-id", "smoke_dist", "--workers", "2", "--iterations", "2",
                    "--tag", "analysis", "--overwrite")),
        Step("Scaling benchmark", module("experiments.benchmark", *benchmark_options)),
        Step("Compare sequential and distributed runs", module("experiments.compare_runs")),
        Step("Worker-failure test", module("experiments.failure_test")),
        Step("Stop containers", docker("compose", "down"), optional=True),
    ]


STAGES = {                       # name -> (check, step builder)
    "smoke": (check_dataset, smoke_steps),
    "ai": (check_dataset, ai_steps),
    "biology": (check_run_exists, biology_steps),
    "distributed": (check_docker, distributed_steps),
}
ALL_ORDER = ["smoke", "ai", "biology", "distributed"]


# ------------------------------------------------------------------ running
def run_stage(name, args, outcomes):
    """Run one stage. Returns False if it failed."""
    check, build = STAGES[name]
    print(f"\n{'=' * 70}\nSTAGE: {name}\n{'=' * 70}")

    if not args.dry_run:
        error = check(args)
        if error:
            print(f"Cannot start stage '{name}': {error}")
            outcomes.append((f"{name}: pre-check", "FAILED", 0.0))
            return False

    steps = build(args)
    for number, step in enumerate(steps, start=1):
        print(f"\n[{number}/{len(steps)}] {step.title}\n    $ {' '.join(step.command)}", flush=True)
        if args.dry_run:
            outcomes.append((step.title, "dry run", 0.0))
            continue

        started = time.time()
        code = subprocess.run(step.command, cwd=ROOT).returncode
        elapsed = time.time() - started

        if code == 0:
            outcomes.append((step.title, "OK", elapsed))
        elif step.optional:
            print(f"    Step failed (exit code {code}) but it is optional; continuing.")
            outcomes.append((step.title, "SKIPPED", elapsed))
        else:
            print(f"\nStep failed with exit code {code}. Scroll up for the error message.")
            outcomes.append((step.title, "FAILED", elapsed))
            return False
    return True


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("stage", choices=[*STAGES, "all"])
    parser.add_argument("--run-id", default="stability_full", help="name of the main 50-iteration run")
    parser.add_argument("--iterations", type=int, default=50, help="iterations of the main run")
    parser.add_argument("--overwrite", action="store_true", help="rerun the main run even if it exists")
    parser.add_argument("--quick", action="store_true", help="shorter benchmark: 1 repeat, 3 and 10 iterations")
    parser.add_argument("--skip-pathway", action="store_true", help="skip the steps that need internet")
    parser.add_argument("--dry-run", action="store_true", help="print the commands only")
    args = parser.parse_args()

    outcomes = []
    for name in (ALL_ORDER if args.stage == "all" else [args.stage]):
        if not run_stage(name, args, outcomes):
            break

    print(f"\n{'=' * 70}\nSUMMARY\n{'=' * 70}")
    for title, status, seconds in outcomes:
        print(f"  {status:<8} {title}" + (f"  ({seconds:.0f} s)" if seconds else ""))

    sys.exit(1 if any(status == "FAILED" for _, status, _ in outcomes) else 0)


if __name__ == "__main__":
    main()