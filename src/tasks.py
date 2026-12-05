"""Task definition shared by the sequential runner and the distributed workers."""

from dataclasses import asdict, dataclass

from src.config import MODEL_NAMES, RANDOM_STATE


@dataclass(frozen=True)
class Task:
    """One unit of work: train + evaluate + explain one model on one random split."""

    task_id: str
    model_name: str
    iteration: int
    seed: int

    def to_dict(self):
        return asdict(self)

    @classmethod
    def from_dict(cls, data):
        return cls(**data)


def make_task_id(model_name, iteration):
    return f"{model_name.lower().replace(' ', '_')}_{iteration:03d}"


def plan_tasks(n_iterations, model_names=MODEL_NAMES, base_seed=RANDOM_STATE):
    """Create one task per (iteration, model).

    All models share the seed of an iteration, so they see the same
    train/test split. That makes model comparisons paired and fair.
    """
    if n_iterations < 1:
        raise ValueError("n_iterations must be at least 1.")

    return [
        Task(make_task_id(model, i), model, i, base_seed + i)
        for i in range(n_iterations)
        for model in model_names
    ]