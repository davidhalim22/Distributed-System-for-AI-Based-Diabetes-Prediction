"""Data access and background jobs for the app.

This module contains no Streamlit code, so it can be tested without a browser.
Every function only READS result files, except save_evidence and the job runner.
"""

import base64
import json
import os
import signal
import subprocess
import sys
import time
import urllib.error
import urllib.request
from functools import lru_cache

import numpy as np
import pandas as pd

from biology.gene_evidence_table import MANUAL_COLUMNS, save_literature
from src.config import (
    BIOLOGY_DIR, CSV_INDEX_COLUMN, DATASET_PATH, DISTRIBUTED_DIR, ID_COLUMN, PROJECT_ROOT,
    RESULTS_DIR, RUNS_DIR, STABILITY_DIR, TARGET_COLUMN,
)
from src.run_store import load_run_summary, load_task_results
from src.stability import consistency_summary

LOG_DIR = RESULTS_DIR / "app_logs"
EVIDENCE_PATH = BIOLOGY_DIR / "gene_evidence_table.csv"
EVIDENCE_LEVELS = ["", "direct", "indirect", "none found"]
DATASET_MISSING_MESSAGE = f"Dataset file not found at {DATASET_PATH.relative_to(PROJECT_ROOT).as_posix()}."

STAGE_DESCRIPTIONS = {
    "smoke": "3 iterations of the AI pipeline - quick check that everything works (about a minute).",
    "ai": "Full run (default 50 iterations), stability analysis and statistical tests.",
    "biology": "Differential expression, pathway enrichment (needs internet) and the gene evidence table.",
    "distributed": "Docker: smoke test, scaling benchmark, run comparison and worker-failure test.",
    "all": "Everything above, in order. Stops at the first failed stage.",
}

LIMITATIONS = [
    "The small number of diabetic samples per test split makes single-split scores noisy.",
    "Thousands of genes for few samples: high risk of overfitting (feature selection is done inside each pipeline).",
    "The random splits overlap, so p-values and spreads across iterations are descriptive, not proof.",
    "SHAP genes and differential expression use the same samples: complementary evidence, not independent validation.",
    "No external validation cohort; SHAP describes model behaviour, not biological causation.",
    "Short tasks mean queue and container overhead can outweigh the benefit of more workers.",
    "Research prototype: predictions are never medical diagnoses.",
]


def read_csv(path):
    """Read a CSV file, or return None if it is missing or empty."""
    try:
        return pd.read_csv(path)
    except (FileNotFoundError, pd.errors.EmptyDataError):
        return None


# ---------------------------------------------------------------- dataset
@lru_cache(maxsize=4)
def _dataset_summary(path, modified):
    columns = pd.read_csv(path, nrows=0).columns
    labels = pd.read_csv(path, usecols=[TARGET_COLUMN])[TARGET_COLUMN]
    return {
        "samples": int(len(labels)),
        "diabetic": int(labels.sum()),
        "non_diabetic": int((labels == 0).sum()),
        "features": len([c for c in columns if c not in (ID_COLUMN, TARGET_COLUMN, CSV_INDEX_COLUMN)]),
    }


def dataset_summary():
    """Sample and feature counts, or None if the dataset file is missing."""
    if not DATASET_PATH.exists():
        return None
    return _dataset_summary(str(DATASET_PATH), DATASET_PATH.stat().st_mtime)


# ------------------------------------------------------------------- runs
def list_runs():
    """One row per finished run (empty DataFrame if there are none)."""
    rows = []
    for path in RUNS_DIR.glob("*/run_summary.json"):
        summary = json.loads(path.read_text(encoding="utf-8"))
        summary.pop("tasks_per_worker", None)
        summary["modified"] = path.stat().st_mtime
        summary["analysed"] = (STABILITY_DIR / summary["run_id"] / "consistent_genes.csv").exists()
        rows.append(summary)
    if not rows:
        return pd.DataFrame()
    return pd.DataFrame(rows).sort_values(["planned_tasks", "modified"], ascending=False).reset_index(drop=True)


def analysed_runs():
    """Run ids that have stability results, largest run first."""
    runs = list_runs()
    return [] if runs.empty else list(runs.loc[runs["analysed"], "run_id"])


def run_summary(run_id):
    try:
        return load_run_summary(run_id)
    except FileNotFoundError:
        return None


def task_timeline(run_id):
    """Start and end time of every task, relative to the submission of the run."""
    results = load_task_results(run_id)
    if not results:
        return pd.DataFrame()
    origin = min(r["submitted_at"] for r in results)
    return pd.DataFrame([{
        "worker": r["worker_id"][:12],
        "task": r["task_id"],
        "start": r["started_at"] - origin,
        "end": r["finished_at"] - origin,
        "redelivered": bool(r["redelivered"]),
    } for r in results])


# ------------------------------------------------------------ AI results
ANALYSIS_FILES = {
    "performance": "performance_summary.csv",
    "frequency": "selection_frequency.csv",
    "between": "jaccard_between_models.csv",
    "across": "jaccard_across_iterations.csv",
    "consistent": "consistent_genes.csv",
    "intervals": "confidence_intervals.csv",
    "tests": "model_tests.csv",
}


def load_analysis(run_id):
    """All analysis tables of a run; a table is None if its file does not exist."""
    return {key: read_csv(STABILITY_DIR / run_id / name) for key, name in ANALYSIS_FILES.items()}


# ------------------------------------------------------- biology results
def load_expression():
    table = read_csv(BIOLOGY_DIR / "differential_expression.csv")
    if table is not None:
        table["gene_symbol"] = table["gene_symbol"].fillna("")
        table["neg_log10_p"] = -np.log10(table["p_value"].clip(lower=1e-300))
    return table


def load_pathways():
    """{'expression' | 'shap': {'table': DataFrame or None, 'notes': str}} for existing results."""
    found = {}
    for source in ("expression", "shap"):
        table = read_csv(BIOLOGY_DIR / f"pathway_enrichment_{source}.csv")
        notes_path = BIOLOGY_DIR / f"pathway_enrichment_{source}_notes.txt"
        if table is not None or notes_path.exists():
            notes = notes_path.read_text(encoding="utf-8") if notes_path.exists() else ""
            found[source] = {"table": table, "notes": notes}
    return found


def load_evidence():
    if not EVIDENCE_PATH.exists():
        return None
    table = pd.read_csv(EVIDENCE_PATH, dtype={c: "string" for c in MANUAL_COLUMNS})
    for column in MANUAL_COLUMNS:
        if column in table:
            table[column] = table[column].fillna("")
    return table


def save_evidence(table):
    save_literature(table)
    table.to_csv(EVIDENCE_PATH, index=False)


# ------------------------------------------------ distributed results
def load_scaling():
    return read_csv(DISTRIBUTED_DIR / "scaling_summary.csv")


def load_failure_reports():
    reports = []
    for path in sorted(RUNS_DIR.glob("*/failure_report.json")):
        reports.append({"run_id": path.parent.name, **json.loads(path.read_text(encoding="utf-8"))})
    return reports


def rabbitmq_status(queue="diabetes_tasks", base_url="http://localhost:15672", user="guest", password="guest"):
    """Queue depth and consumer count from the RabbitMQ management API."""
    request = urllib.request.Request(f"{base_url}/api/queues/%2F/{queue}")
    token = base64.b64encode(f"{user}:{password}".encode()).decode()
    request.add_header("Authorization", f"Basic {token}")
    try:
        with urllib.request.urlopen(request, timeout=2) as response:
            data = json.load(response)
    except (urllib.error.URLError, OSError, ValueError) as error:
        return {"ok": False, "error": str(error)}
    return {
        "ok": True,
        "ready": data.get("messages_ready", 0),
        "unacknowledged": data.get("messages_unacknowledged", 0),
        "consumers": data.get("consumers", 0),
    }


# ----------------------------------------------------------- project status
def project_status():
    """Checklist of which result groups exist."""
    runs = analysed_runs()
    best = runs[0] if runs else None
    pathways = load_pathways()
    return [
        {"course": "Shared", "item": "Dataset file", "done": DATASET_PATH.exists(),
         "detail": str(DATASET_PATH.relative_to(PROJECT_ROOT))},
        {"course": "AI", "item": "Stability analysis", "done": best is not None,
         "detail": f"run '{best}'" if best else "python run_all.py ai"},
        {"course": "RM", "item": "Statistical tests",
         "done": best is not None and (STABILITY_DIR / best / "model_tests.csv").exists(),
         "detail": "model_tests.csv"},
        {"course": "CB", "item": "Differential expression",
         "done": (BIOLOGY_DIR / "differential_expression.csv").exists(),
         "detail": "python run_all.py biology"},
        {"course": "CB", "item": "Pathway enrichment", "done": bool(pathways),
         "detail": ", ".join(pathways) if pathways else "needs internet"},
        {"course": "CB", "item": "Gene evidence table", "done": EVIDENCE_PATH.exists(),
         "detail": "Review the cited papers and evidence levels on the Biology page."},
        {"course": "DS", "item": "Scaling benchmark", "done": load_scaling() is not None,
         "detail": "python run_all.py distributed"},
        {"course": "DS", "item": "Worker-failure test", "done": bool(load_failure_reports()),
         "detail": "failure_report.json"},
    ]


# ------------------------------------------------------------ key findings
def _rq1(analysis):
    lines = []
    performance = analysis.get("performance")
    if performance is not None:
        for _, row in performance.iterrows():
            lines.append(f"{row['model']}: balanced accuracy {row['balanced_accuracy_mean']:.3f} "
                         f"+/- {row['balanced_accuracy_std']:.3f}, recall {row['recall_mean']:.3f}, "
                         f"PR-AUC {row['pr_auc_mean']:.3f}")
        by_pr = performance.loc[performance["pr_auc_mean"].idxmax(), "model"]
        by_balanced = performance.loc[performance["balanced_accuracy_mean"].idxmax(), "model"]
        lines.append(f"Highest mean PR-AUC: {by_pr}. Highest mean balanced accuracy: {by_balanced}.")
    return {"rq": "RQ1", "question": "How accurately can the models predict diabetes status?", "lines": lines}


def _rq2(analysis):
    lines = []
    consistent = analysis.get("consistent")
    if consistent is not None:
        top = consistent.sort_values("mean_frequency", ascending=False).head(5)
        genes = ", ".join(f"{row.gene} ({row.mean_frequency:.2f})" for row in top.itertuples())
        lines.append(f"Genes most often in the top list (mean selection frequency over models): {genes}")
    return {"rq": "RQ2", "question": "Which genes contribute most according to SHAP?", "lines": lines}


def _rq3(analysis):
    lines = []
    for key, label in (("between", "Between models"), ("across", "Across iterations")):
        table = analysis.get(key)
        if table is not None:
            for row in table.itertuples():
                lines.append(f"{label} - {row.comparison}: Jaccard {row.jaccard_mean:.3f} +/- {row.jaccard_std:.3f}")
    consistent = analysis.get("consistent")
    if consistent is not None:
        for row in consistency_summary(consistent).itertuples():
            names = f" ({row.genes})" if row.n_genes else ""
            noun = "gene" if row.n_genes == 1 else "genes"
            lines.append(f"{row.n_genes} {noun} appeared in every model's top list "
                         f"on at least {row.threshold:.0%} of its splits{names}.")
    return {"rq": "RQ3", "question": "How consistent are the important genes?", "lines": lines}


def _rq4():
    lines = []
    expression = load_expression()
    if expression is not None:
        significant = int((expression["adj_p_value"] < 0.05).sum())
        lines.append(f"{significant} of {len(expression)} genes pass FDR < 0.05 in differential expression.")
    for source, found in load_pathways().items():
        count = 0 if found["table"] is None else len(found["table"])
        dataset = next((line for line in found["notes"].splitlines() if line.startswith("Dataset: ")), "")
        context = f" for {dataset.removeprefix('Dataset: ')}" if dataset else ""
        term = "term" if count == 1 else "terms"
        lines.append(f"The {source} pathway analysis{context} returned {count} enriched {term}.")
    evidence = load_evidence()
    if evidence is not None and "supporting_reference_doi" in evidence:
        reviewed = evidence[MANUAL_COLUMNS].apply(lambda col: col.str.strip().ne("")).all(axis=1)
        lines.append(f"The literature review covers {reviewed.sum()} of {len(evidence)} listed genes.")
        for row in evidence.loc[reviewed & evidence["consistent"]].itertuples():
            citation = f"[{row.gene}](https://doi.org/{row.supporting_reference_doi})"
            lines.append(f"{citation} ({row.evidence_level}). {row.diabetes_relevance} {row.notes}")
    return {"rq": "RQ4", "question": "Are the consistent genes supported by biological literature?", "lines": lines}


def _rq5():
    lines = []
    scaling = load_scaling()
    if scaling is not None:
        distributed = scaling[scaling["mode"] == "distributed"].dropna(subset=["speedup"])
        if not distributed.empty:
            best = distributed.loc[distributed["speedup"].idxmax()]
            worst = distributed.loc[distributed["speedup"].idxmin()]
            lines.append(f"Highest speedup: {best['speedup']:.2f}x with {int(best['workers'])} workers on "
                         f"{int(best['planned_tasks'])} tasks (parallel efficiency {best['parallel_efficiency']:.2f}).")
            lines.append(f"Lowest speedup: {worst['speedup']:.2f}x with {int(worst['workers'])} workers on "
                         f"{int(worst['planned_tasks'])} tasks.")
    for report in load_failure_reports():
        lines.append(f"Failure test '{report['run_id']}': {report['completed_tasks']}/{report['planned_tasks']} tasks "
                     f"completed, {report['unique_task_ids']} unique results, "
                     f"{report['redelivered_tasks']} re-delivered after the worker was killed.")
    return {"rq": "RQ5", "question": "How does distributed execution affect runtime and fault tolerance?", "lines": lines}


def key_findings(run_id):
    """Headline facts per research question, built only from existing result files."""
    analysis = load_analysis(run_id) if run_id else {}
    return [_rq1(analysis), _rq2(analysis), _rq3(analysis), _rq4(), _rq5()]


def findings_markdown(findings):
    parts = ["# Key findings", "",
             "_Generated from the result files. Check every number against the files before citing it._", ""]
    for item in findings:
        parts.append(f"## {item['rq']}: {item['question']}")
        parts += [f"- {line}" for line in item["lines"]] or ["- (no results yet)"]
        parts.append("")
    parts += ["## Limitations", ""] + [f"- {text}" for text in LIMITATIONS]
    return "\n".join(parts)


# ------------------------------------------------------- background jobs
def start_job(stage, run_id, iterations, overwrite=False, quick=False, skip_pathway=False):
    """Start `python run_all.py <stage>` in the background. Returns (process, log path)."""
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    log_path = LOG_DIR / f"{time.strftime('%Y%m%d_%H%M%S')}_{stage}.log"

    command = [sys.executable, "-u", str(PROJECT_ROOT / "run_all.py"), stage,
               "--run-id", run_id, "--iterations", str(iterations)]
    for flag, enabled in (("--overwrite", overwrite), ("--quick", quick), ("--skip-pathway", skip_pathway)):
        if enabled:
            command.append(flag)

    options = {} if os.name == "nt" else {"start_new_session": True}
    with open(log_path, "w", encoding="utf-8") as log_file:
        process = subprocess.Popen(command, cwd=PROJECT_ROOT, stdout=log_file, stderr=subprocess.STDOUT,
                                   env={**os.environ, "PYTHONUNBUFFERED": "1"}, **options)
    return process, log_path


def stop_job(process):
    """Stop the job and all processes it started."""
    if process.poll() is not None:
        return
    if os.name == "nt":
        subprocess.run(["taskkill", "/PID", str(process.pid), "/T", "/F"], capture_output=True)
    else:
        os.killpg(os.getpgid(process.pid), signal.SIGTERM)


def read_log_tail(path, max_lines=200):
    """Last lines of a log file. Progress lines that end in '\\r' are collapsed like in a terminal."""
    try:
        text = open(path, encoding="utf-8", errors="replace").read()
    except FileNotFoundError:
        return ""
    lines = []
    for physical in text.split("\n"):
        parts = [p for p in physical.split("\r") if p]
        lines.append(parts[-1] if parts else "")
    return "\n".join(lines[-max_lines:])


def list_logs():
    """Log files, newest first."""
    return sorted(LOG_DIR.glob("*.log"), reverse=True) if LOG_DIR.exists() else []
