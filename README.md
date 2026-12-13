# Distributed System for AI-Based Diabetes Prediction

A research project that combines **machine learning, explainable AI, computational biology, and distributed computing** to study gene-expression patterns associated with type 2 diabetes (T2D).

The project uses human pancreatic-islet gene-expression data from GEO studies **GSE41762** and **GSE76894**. It compares Logistic Regression, Random Forest, and XGBoost, uses SHAP to analyse feature importance, examines gene-selection stability, performs differential-expression and pathway analyses, and benchmarks a RabbitMQ-based coordinator-worker system.

> **Research prototype only.** The models classify the diabetes status recorded for a sample. They are not medical diagnostic tools and do not predict an individual's future diabetes risk. SHAP describes model behaviour; it does not establish biological causality.

---

## Table of Contents

1. [Project Overview](#project-overview)
2. [Research Questions](#research-questions)
3. [Dataset](#dataset)
4. [Methodology](#methodology)
5. [Main Results](#main-results)
6. [System Architecture](#system-architecture)
7. [Repository Structure](#repository-structure)
8. [Requirements](#requirements)
9. [Installation](#installation)
10. [Running the Project](#running-the-project)
11. [Dashboard](#dashboard)
12. [Generated Outputs](#generated-outputs)
13. [Reproducibility and Limitations](#reproducibility-and-limitations)
14. [Troubleshooting](#troubleshooting)
15. [Team and Courses](#team-and-courses)
16. [References](#references)

---

## 1. Project Overview

This project investigates diabetes-related gene-expression patterns using machine-learning models and evaluates how distributed computing can improve the execution of repeated experiments.

The project consists of four main areas:

| Area | Main Components |
|---|---|
| Artificial Intelligence | Machine learning, model evaluation, SHAP, gene-selection stability |
| Computational Biology | Differential expression, pathway enrichment, gene evidence |
| Distributed Systems | RabbitMQ, Docker, worker management, performance benchmarking |
| Research Methodology | Repeated experiments, statistical tests, confidence intervals |

### Main Features

- Three machine-learning models: Logistic Regression, Random Forest, and XGBoost.
- SHAP explanations to identify important gene-expression features.
- Gene-selection frequency and Jaccard similarity analysis.
- Differential-expression analysis between diabetic and non-diabetic samples.
- Biological pathway enrichment using g:Profiler.
- RabbitMQ-based task distribution.
- Docker-based coordinator-worker deployment.
- Worker-failure testing and task recovery.
- Streamlit dashboard for viewing results and running experiments.

---

## 2. Research Questions

The project addresses five research questions:

1. **RQ1:** How accurately can Logistic Regression, Random Forest, and XGBoost classify diabetes status from gene-expression data?
2. **RQ2:** Which genes contribute most to each model's predictions according to SHAP?
3. **RQ3:** How consistent are SHAP-important genes across models and random splits?
4. **RQ4:** How strongly are consistently important genes supported by biological literature and expression analysis?
5. **RQ5:** How does distributed execution affect runtime, scalability, resource use, and fault tolerance?

---

## 3. Dataset

The main analysis uses the processed dataset:

`data/processed/merged_GSE41762_GSE76894.csv`

### Dataset Summary

| Property | Value |
|---|---:|
| Total samples | 180 |
| Gene-expression features | 12,510 |
| Non-diabetic samples | 141 |
| Diabetic samples | 39 |

The dataset combines two Gene Expression Omnibus (GEO) studies:

| GEO Study | Platform | Non-Diabetic | Diabetic | Total |
|---|---|---:|---:|---:|
| [GSE41762](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE41762) | GPL6244 - Human Gene 1.0 ST | 57 | 20 | 77 |
| [GSE76894](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE76894) | GPL570 - Human Genome U133 Plus 2.0 | 84 | 19 | 103 |
| **Combined** | | **141** | **39** | **180** |

### Dataset Columns

- `Sample_ID`: Unique identifier for each sample.
- Gene-expression columns: Numerical gene-expression measurements.
- `Diabetes_Status`: Target variable used for classification.

The target variable uses the following labels:

| Value | Meaning |
|---|---|
| 0 | Non-diabetic |
| 1 | Diabetic |

`Sample_ID` is excluded from the model input features.

The main pipeline starts from the processed combined CSV. The upstream cross-platform probe mapping and merging process is not recreated by the automated analysis stages in this repository.

---

## 4. Methodology

### 4.1 Machine-Learning Models

The project evaluates three classification algorithms:

**Logistic Regression**
- Used as a linear classification baseline.
- Includes feature standardisation.
- Uses `C=0.1`.

**Random Forest**
- Uses an ensemble of decision trees.
- Supports nonlinear relationships.
- Uses balanced class weights.

**XGBoost**
- Uses gradient-boosted decision trees.
- Supports complex feature relationships.
- Uses `scale_pos_weight=6`.

All models use median imputation and ANOVA feature selection, selecting up to 50 features using the training data.

### 4.2 Model Evaluation

The main analysis performs 50 stratified 80/20 train/test splits.

Each iteration produces three independent experiment tasks:

1. Logistic Regression
2. Random Forest
3. XGBoost

This results in:

- 50 experiment iterations.
- 3 models per iteration.
- 150 total experiment tasks.
- 144 training samples and 36 test samples per iteration.

The models use the same train/test split within each iteration to allow fair comparisons.

The evaluation metrics include:

- Accuracy
- Balanced Accuracy
- Precision
- Recall
- F1 Score
- ROC-AUC
- PR-AUC

### 4.3 SHAP Analysis

SHAP is used to explain the influence of gene-expression features on model predictions.

The analysis calculates mean absolute SHAP values for the diabetic class using held-out test samples.

The results are used to identify important genes and examine how consistently they appear across different models and experiment splits.

### 4.4 Gene Stability Analysis

Gene-selection stability is evaluated using:

**Selection Frequency**

Measures how often a gene appears in the top 20 SHAP-ranked genes across 50 iterations.

**Jaccard Similarity**

Measures the overlap between two gene lists.

The project compares:

- Logistic Regression vs Random Forest.
- Logistic Regression vs XGBoost.
- Random Forest vs XGBoost.
- Gene selections across different experiment iterations.

The default consistency threshold is 50% for every model.

### 4.5 Computational Biology Analysis

The biology component includes three main analyses:

**Differential Expression**

Uses Welch's t-test to compare gene-expression levels between diabetic and non-diabetic samples. P-values are adjusted using the Benjamini-Hochberg procedure.

**Pathway Enrichment**

Uses g:Profiler to identify biological processes and pathways associated with selected genes.

The analysis includes:
- Gene Ontology Biological Processes.
- KEGG pathways.
- Reactome pathways.

**Gene Evidence Table**

Combines SHAP selection frequency, expression statistics, and literature findings to provide supporting biological context for selected genes.

### 4.6 Distributed Computing

The distributed system uses a coordinator-worker architecture.

The coordinator creates experiment tasks and publishes them to RabbitMQ. Workers consume tasks from the queue, execute the assigned experiments, and save their results.

The benchmark compares:

- Sequential execution.
- One worker.
- Two workers.
- Four workers.

It measures execution time, throughput, CPU usage, memory consumption, queue waiting time, speedup, and parallel efficiency.

---

## 5. Main Results

### 5.1 Model Performance

Mean performance across 50 experiment splits:

| Metric | Logistic Regression | Random Forest | XGBoost |
|---|---:|---:|---:|
| Accuracy | **0.7828 ± 0.0569** | 0.7678 ± 0.0649 | 0.7244 ± 0.0889 |
| Balanced Accuracy | **0.7398 ± 0.0806** | 0.7195 ± 0.0931 | 0.7345 ± 0.0965 |
| Precision | **0.5154 ± 0.0987** | 0.4914 ± 0.1305 | 0.4481 ± 0.1272 |
| Recall | 0.6625 ± 0.1541 | 0.6325 ± 0.1793 | **0.7525 ± 0.1567** |
| F1 Score | **0.5734 ± 0.1069** | 0.5443 ± 0.1309 | 0.5542 ± 0.1204 |
| ROC-AUC | **0.8419 ± 0.0726** | 0.8151 ± 0.0889 | 0.8317 ± 0.0829 |
| PR-AUC | 0.6438 ± 0.1367 | 0.5999 ± 0.1526 | **0.6451 ± 0.1525** |

Logistic Regression achieved the highest mean balanced accuracy, F1 score, and ROC-AUC. XGBoost achieved the highest recall and PR-AUC.

### 5.2 Consistent SHAP Genes

Six genes appeared in the top 20 SHAP-ranked genes in at least 50% of the experiment splits for every model.

| Gene | Logistic Regression | Random Forest | XGBoost |
|---|---:|---:|---:|
| SLC2A2 | 100% | 100% | 100% |
| IAPP | 98% | 100% | 100% |
| HHATL | 94% | 100% | 100% |
| CHL1 | 98% | 100% | 90% |
| ERO1B | 88% | 100% | 100% |
| C15orf59 | 52% | 94% | 90% |

Random Forest and XGBoost achieved the highest average between-model Jaccard similarity on the same split, with a mean score of **0.661**.

### 5.3 Differential Expression and Pathways

The differential-expression analysis identified:

- 665 genes with adjusted p-values below 0.05.
- 550 genes with lower mean expression in diabetic samples.
- 115 genes with higher mean expression in diabetic samples.

The pathway enrichment results included:

- 67 significant terms for the differentially expressed genes.
- 3 significant terms for the six consistent SHAP genes.

### 5.4 Distributed System Performance

Mean execution time across three benchmark repetitions:

| Workload | Sequential | 1 Worker | 2 Workers | 4 Workers |
|---|---:|---:|---:|---:|
| 9 tasks | 3.87 s | 4.05 s | 2.47 s | **1.74 s** |
| 30 tasks | 13.20 s | 13.58 s | 7.94 s | **6.50 s** |
| 150 tasks | 75.27 s | 68.46 s | 45.89 s | **29.74 s** |

Four workers achieved the shortest execution time for every workload.

For 150 tasks:

- Sequential execution: 75.27 seconds.
- Four-worker execution: 29.74 seconds.
- Speedup: 2.53×.
- Parallel efficiency: 63.3%.
- Throughput: 5.05 tasks per second.

### 5.5 Resource Consumption

Results for the largest workload of 150 tasks:

| Configuration | Mean CPU Usage | Peak Memory |
|---|---:|---:|
| Sequential | 91.9% | 717.2 MiB |
| 1 Worker | 88.2% | 329.9 MiB |
| 2 Workers | 175.8% | 577.6 MiB |
| 4 Workers | 340.7% | 1,073.6 MiB |

CPU usage is aggregated across the runner and worker containers, so it can exceed 100%.

Four workers achieved the best performance but required the most CPU and memory resources.

### 5.6 Worker Failure Testing

A worker-failure test was conducted using two workers and 30 tasks.

One worker was stopped while tasks were being processed.

| Metric | Result |
|---|---:|
| Planned Tasks | 30 |
| Completed Tasks | 30 |
| Unique Task Results | 30 |
| Redelivered Tasks | 1 |
| Approximate Recovery Time | 4.25 seconds |

The test demonstrated that RabbitMQ could redeliver an unfinished task and allow the remaining worker to complete it.

The system uses at-least-once delivery and idempotent result storage. It does not claim exactly-once task execution.

---

## 6. System Architecture

The system consists of four main components:

1. **Coordinator:** Generates experiment tasks and publishes them to RabbitMQ.
2. **RabbitMQ:** Stores tasks and distributes them to available workers.
3. **Workers:** Execute machine-learning experiments and save their results.
4. **Result Storage:** Stores task results and experiment summaries as JSON files.

### Architecture Diagram

```text
                    publish tasks
+-------------+ ----------------------> +----------------------+
| Coordinator |                          | RabbitMQ Task Queue  |
+-------------+                          +----------------------+
                                                |
                                      distributes tasks
                         +----------------------+----------------------+
                         |                      |                      |
                    +-----------+          +-----------+          +-----------+
                    | Worker 1  |          | Worker 2  |   ...    | Worker N  |
                    +-----------+          +-----------+          +-----------+
                         |                      |                      |
                         +----------------------+----------------------+
                                                |
                                         save JSON results
                                                v
                                  results/runs/<run_id>/tasks/

              Repeated failures (up to 3 attempts)
                              |
                              v
                       Dead-letter Queue
```

### Task Processing Workflow

1. The coordinator generates tasks based on the selected workload.
2. Each task receives a unique identifier.
3. Tasks are published as persistent messages to RabbitMQ.
4. RabbitMQ stores the messages in the task queue.
5. Available workers consume and execute tasks.
6. Workers save their results as JSON files.
7. Workers acknowledge messages after successfully saving results.
8. The coordinator collects completed results and generates a summary.

### Worker Reliability

- Workers use `prefetch_count = 1`.
- Messages are acknowledged only after results are saved.
- Unacknowledged tasks can be redelivered after worker disconnection.
- Task results are written atomically using their task identifiers.
- Repeated failures can be routed to a dead-letter queue.
- The maximum number of processing attempts is three.

All benchmark containers run on the same physical computer. Therefore, the benchmark evaluates concurrency across containers and processes on one host rather than communication across separate physical machines.

---

## 7. Repository Structure

```text
project-root/
│
├── run_all.py
├── README.md
├── requirements.txt
├── requirements-worker.txt
├── Dockerfile
├── docker-compose.yml
│
├── app/
│   ├── Home.py
│   ├── services.py
│   ├── ui.py
│   ├── demo.py
│   └── pages/
│       ├── AI Models
│       ├── Biology
│       ├── Distributed Systems
│       ├── Research Summary
│       ├── Prediction Demo
│       └── Run Experiments
│
├── src/
│   ├── config.py
│   ├── preprocessing.py
│   ├── models.py
│   ├── evaluation.py
│   ├── gene_labels.py
│   ├── tasks.py
│   ├── run_store.py
│   ├── task_runner.py
│   ├── explain.py
│   └── stability.py
│
├── experiments/
│   ├── run_sequential.py
│   ├── analyze_stability.py
│   ├── statistical_tests.py
│   ├── benchmark.py
│   ├── failure_test.py
│   └── compare_runs.py
│
├── distributed/
│   ├── rabbit.py
│   ├── worker.py
│   └── coordinator.py
│
├── biology/
│   ├── differential_expression.py
│   ├── pathway_enrichment.py
│   ├── gene_evidence_table.py
│   └── gene_literature.csv
│
├── data/
│   └── processed/
│
├── notebooks/
│
└── results/
    ├── runs/
    ├── stability/
    ├── biology/
    ├── distributed/
    └── models/
```

### Important Directories

| Directory | Purpose |
|---|---|
| `app/` | Streamlit dashboard |
| `src/` | Shared machine-learning and experiment code |
| `experiments/` | Model experiments and distributed benchmarks |
| `distributed/` | RabbitMQ coordinator and worker implementation |
| `biology/` | Differential-expression and pathway analysis |
| `data/processed/` | Processed gene-expression datasets |
| `notebooks/` | Jupyter notebooks for exploration |
| `results/` | Generated experiment outputs |

---

## 8. Requirements

Before running the project, make sure the following are installed:

| Requirement | Purpose |
|---|---|
| Python 3.12 or newer | Runs the Python application |
| Docker Desktop | Runs the distributed system |
| Docker Compose | Manages containers |
| Git | Clones the repository |
| Internet connection | Required for pathway enrichment |

---

## 9. Installation

### Step 1: Clone the Repository

```bash
git clone https://github.com/davidhalim22/Distributed-System-for-AI-Based-Diabetes-Prediction.git

cd Distributed-System-for-AI-Based-Diabetes-Prediction
```

### Step 2: Create a Virtual Environment

**Windows PowerShell:**

```powershell
python -m venv .venv

Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass

.venv\Scripts\Activate.ps1
```

**macOS / Linux:**

```bash
python3 -m venv .venv

source .venv/bin/activate
```

### Step 3: Install Dependencies

```bash
python -m pip install --upgrade pip

python -m pip install -r requirements.txt
```

The host requirements include JupyterLab.

To open the notebooks:

```bash
jupyter lab
```

The worker Docker image installs its dependencies separately using:

`requirements-worker.txt`

---

## 10. Running the Project

Run all commands from the project root with the virtual environment activated.

### Recommended: Use the Main Runner

The project includes `run_all.py` to execute the different stages.

| Command | Description |
|---|---|
| `python run_all.py smoke` | Runs a short test with 3 iterations and 9 tasks. |
| `python run_all.py ai` | Runs the 50-iteration AI analysis, stability analysis, and statistical tests. |
| `python run_all.py biology` | Runs differential expression, pathway enrichment, and the gene evidence table. |
| `python run_all.py distributed` | Runs Docker benchmarks and worker-failure testing. |
| `python run_all.py all` | Runs all stages in sequence. |

### Run the Complete Project

```bash
python run_all.py all
```

Make sure Docker Desktop is running before executing the distributed stage.

### Additional Options

| Option | Description |
|---|---|
| `--run-id NAME` | Sets the experiment run name. |
| `--iterations N` | Sets the number of model experiment iterations. Default: 50. |
| `--overwrite` | Re-runs an existing AI analysis. |
| `--quick` | Runs a shorter distributed benchmark. |
| `--skip-pathway` | Skips online pathway enrichment. |
| `--dry-run` | Displays commands without executing them. |

### Examples

Run the AI analysis again:

```bash
python run_all.py ai --overwrite
```

Run 20 iterations with a new run ID:

```bash
python run_all.py ai --run-id my_analysis --iterations 20 --overwrite
```

Run the biology analysis for the same run:

```bash
python run_all.py biology --run-id my_analysis
```

Skip pathway enrichment:

```bash
python run_all.py biology --skip-pathway
```

Run a shorter distributed benchmark:

```bash
python run_all.py distributed --quick
```

Preview the complete workflow:

```bash
python run_all.py all --dry-run
```

> **Note:** The AI stage reuses an existing run unless `--overwrite` is supplied. Use a new `--run-id` when starting a separate analysis. Pass the same ID to later stages that depend on that analysis.

### Individual Commands

For users who want to run each component separately:

**AI and Research Methodology**

```bash
python -m experiments.run_sequential --run-id stability_merged_GSE41762_GSE76894 --iterations 50 --tag analysis

python -m experiments.analyze_stability --run-id stability_merged_GSE41762_GSE76894 --top-n 20 --threshold 0.5

python -m experiments.statistical_tests --run-id stability_merged_GSE41762_GSE76894
```

**Computational Biology**

```bash
python -m biology.differential_expression

python -m biology.pathway_enrichment --source expression

python -m biology.pathway_enrichment --source shap --run-id stability_merged_GSE41762_GSE76894

python -m biology.gene_evidence_table --run-id stability_merged_GSE41762_GSE76894
```

**Distributed Systems**

Docker Desktop must be running.

```bash
docker compose build

docker compose up -d --scale worker=2 worker

docker compose run --rm runner python -m distributed.coordinator --run-id smoke_dist --workers 2 --iterations 2 --tag analysis

python -m experiments.benchmark

python -m experiments.compare_runs

python -m experiments.failure_test

docker compose down
```

---

## 11. Dashboard

The project includes a Streamlit dashboard for viewing experiment results.

### Start the Dashboard

```bash
streamlit run app/Home.py
```

If the command is not recognised:

```bash
python -m streamlit run app/Home.py
```

Open the application in your browser:

**http://localhost:8501**

### Dashboard Pages

| Page | Description |
|---|---|
| Home | Dataset information and available results |
| AI Models | Model metrics, confidence intervals, SHAP gene frequency, Jaccard similarity, and statistical tests |
| Biology | Differential-expression results, pathway enrichment, and gene evidence |
| Distributed Systems | Scaling results, worker status, failure testing, and RabbitMQ information |
| Research Summary | Main research findings and limitations |
| Prediction Demo | SHAP explanations for selected held-out samples |
| Run Experiments | Starts experiment stages and displays execution logs |

The dashboard reads the configured dataset and saved results. Run the relevant experiment stage before opening pages whose outputs are not yet available.

The Prediction Demo is an educational model-explanation feature, not a medical diagnostic tool.

---

## 12. Generated Outputs

The project automatically saves experiment results under the `results/` directory.

| Location | Contents |
|---|---|
| `results/runs/<run_id>/tasks/*.json` | Model metrics, SHAP importance, and task timings |
| `results/runs/<run_id>/run_summary.json` | Execution time, throughput, queue waiting time, and redelivery information |
| `results/stability/<run_id>/performance_summary.csv` | Mean and standard deviation of model metrics |
| `results/stability/<run_id>/selection_frequency.csv` | Gene-selection frequency |
| `results/stability/<run_id>/consistent_genes.csv` | Consistent genes across models |
| `results/stability/<run_id>/jaccard_*.csv` | Jaccard similarity results |
| `results/stability/<run_id>/confidence_intervals.csv` | Bootstrap confidence intervals |
| `results/stability/<run_id>/model_tests.csv` | Statistical comparison results |
| `results/biology/differential_expression.csv` | Gene-expression differences and adjusted p-values |
| `results/biology/pathway_enrichment_*.csv` | Pathway enrichment results |
| `results/biology/gene_evidence_table.csv` | Gene evidence and literature information |
| `results/distributed/scaling_summary.csv` | Distributed benchmark measurements |
| `results/distributed/scaling_comparison.png` | Runtime and speedup comparison plot |
| `results/runs/failure_01/failure_report.json` | Worker-failure experiment results |

The exact output folders for the main model analysis depend on the selected `run_id`.

---

## 13. Reproducibility and Limitations

### Reproducibility

- The default model analysis uses 50 stratified splits with seeds 42–91.
- The models use fixed random-state settings where applicable.
- All three models use matching train/test splits within each iteration.
- Feature imputation and feature selection are fitted using training data.
- The sequential baseline and distributed workers use the same task-processing function and Docker image.
- Host and worker dependencies are maintained separately.

### Limitations

- The dataset contains 180 samples, including only 39 diabetic samples.
- Each test split contains eight diabetic samples, so correctly identifying one additional diabetic sample changes recall by 12.5 percentage points.
- The 50 splits reuse samples and do not represent independent validation cohorts.
- The two GEO studies use different microarray platforms and study definitions.
- The analysis does not include a separate external validation dataset.
- A large number of features compared with the number of samples creates an overfitting risk.
- SHAP and differential-expression analysis use the same sample pool, so their agreement is not independent validation.
- Distributed benchmarks run on one physical computer.
- The worker-failure test covers one interrupted worker and one redelivered task, not all possible failure scenarios.

---

## 14. Troubleshooting

| Problem | Solution |
|---|---|
| `streamlit` is not recognised | Run `python -m streamlit run app/Home.py`. |
| PowerShell cannot activate the virtual environment | Run `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass`, then activate again. |
| Docker is not installed or not running | Install and start Docker Desktop. |
| `ModuleNotFoundError: src` | Run commands from the project root using `python -m ...`. |
| Dataset not found | Check that the processed CSV exists in `data/processed/`. |
| Run already exists | Use a new `--run-id` or add `--overwrite` to the AI-stage command. |
| Pathway enrichment fails | Check the internet connection or use `--skip-pathway`. |
| Installation fails due to a long Windows path | Move the project to a shorter directory path and retry. |

---

## 15. Team and Courses

### Team Members

| Member | Student ID |
|---|---|
| David Nathanael Halim | 2802569346 |
| Imanuel Sheva G Simanjuntak | 2802499592 |

### Course Contributions

| Tag | Course | Project Contribution |
|---|---|---|
| AI | COMP6065001 Artificial Intelligence | Machine-learning models, evaluation, SHAP, and gene stability |
| CB | SCIE6062001 Computational Biology | Differential expression, pathway enrichment, and gene evidence |
| DS | COMP6705001 Distributed Systems | RabbitMQ, workers, scaling, and fault tolerance |
| RM | COMP6696001 Research Methodology | Research design, statistical tests, and experiment documentation |

---

## 16. References

1. RabbitMQ, [Consumer Acknowledgements and Publisher Confirms](https://www.rabbitmq.com/docs/confirms).
2. Docker, [Docker Compose Documentation](https://docs.docker.com/compose/).
3. G. M. Amdahl, "Validity of the Single Processor Approach to Achieving Large Scale Computing Capabilities," *Proceedings of the Spring Joint Computer Conference*, 1967, pp. 483–485. [DOI: 10.1145/1465482.1465560](https://doi.org/10.1145/1465482.1465560).
4. A. Rosengren, L. Groop, and E. Renström, [GSE41762 - Expression data from human pancreatic islets](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE41762), NCBI Gene Expression Omnibus.
5. M. Solimena et al., [GSE76894 - IMIDIA pancreatic-islet expression data from organ donors](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE76894), NCBI Gene Expression Omnibus.
6. S. M. Lundberg and S.-I. Lee, [A Unified Approach to Interpreting Model Predictions](https://proceedings.neurips.cc/paper_files/paper/2017/hash/8a20a8621978632d76c43dfd28b67767-Abstract.html), *Advances in Neural Information Processing Systems*, 2017.
7. Additional gene-level literature references are maintained in [`biology/gene_literature.csv`](biology/gene_literature.csv).

---

## AI Assistance and External Code

Parts of this project were developed with AI assistance (Claude) and reviewed by the team. The AI-use declaration is submitted separately with the course reports.

The final course submission should identify which parts were developed by the team and which parts were adapted from external sources.

---