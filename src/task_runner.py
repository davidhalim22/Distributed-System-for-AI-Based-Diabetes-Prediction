"""Runs one task. Used by BOTH the sequential runner and the distributed workers,
so the two execution modes differ only in how tasks are scheduled."""

import time
from functools import lru_cache

from src.config import LOGISTIC_C, TEST_SIZE
from src.evaluation import evaluate_model
from src.explain import compute_shap_importance
from src.models import build_logistic_model, build_random_forest_model, build_xgboost_model
from src.preprocessing import load_dataset, prepare_features_target, split_dataset
from src.run_store import result_exists, save_task_result

MODEL_BUILDERS = {
    "Logistic Regression": lambda n_features: build_logistic_model(n_features, C=LOGISTIC_C),
    "Random Forest": build_random_forest_model,
    "XGBoost": build_xgboost_model,
}


@lru_cache(maxsize=1)
def load_data():
    """Load the dataset once per process."""
    return prepare_features_target(load_dataset())


def warm_up():
    """Load the data before timing starts, so file reading is not counted as task time."""
    load_data()


def run_task(task):
    """Split -> train -> evaluate -> explain. Returns a JSON-serialisable dict."""
    X, y = load_data()
    X_train, X_test, y_train, y_test = split_dataset(X, y, test_size=TEST_SIZE, random_state=task.seed)

    model = MODEL_BUILDERS[task.model_name](X_train.shape[1])
    model.fit(X_train, y_train)

    metrics, _, _ = evaluate_model(model, X_test, y_test)
    importance = compute_shap_importance(model, X_train, X_test)

    return {
        "task_id": task.task_id,
        "model": task.model_name,
        "iteration": task.iteration,
        "seed": task.seed,
        "metrics": {name: float(value) for name, value in metrics.items()},
        "shap_importance": {gene: float(value) for gene, value in importance.items()},
    }


def process_task(task, run_id, worker_id, submitted_at=None, redelivered=False):
    """Run a task, add timing information and store the result.

    Returns False (and does nothing) if the result already exists, which
    happens when a message is delivered more than once.
    """
    if result_exists(run_id, task.task_id):
        return False

    started_at = time.time()
    result = run_task(task)
    finished_at = time.time()

    result.update(
        worker_id=worker_id,
        submitted_at=submitted_at if submitted_at is not None else started_at,
        started_at=started_at,
        finished_at=finished_at,
        queue_wait_seconds=max(0.0, started_at - submitted_at) if submitted_at is not None else 0.0,
        redelivered=redelivered,
    )
    save_task_result(run_id, result)
    return True