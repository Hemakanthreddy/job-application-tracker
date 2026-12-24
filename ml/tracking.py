"""Record training runs with MLflow so they can be compared later.

Every run stores its settings (parameters), results (metrics), the data
fingerprints and the model files. Runs are kept in a local SQLite file (mlflow.db)
and folder (mlruns/), neither committed unless another tracking URI is given.

    python -m ml.train --track            # train and record a run
    python -m ml.compare                  # table of all recorded runs
    mlflow ui --backend-store-uri sqlite:///mlflow.db
                                          # browse runs (needs `pip install mlflow`)
"""

import os
import sys
from pathlib import Path

# No usage reports sent to MLflow, no tips printed.
os.environ.setdefault("MLFLOW_DISABLE_TELEMETRY", "true")
os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

import mlflow  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_TRACKING_URI = f"sqlite:///{ROOT / 'mlflow.db'}"
EXPERIMENT = "email_status"


def _flat_metrics(metadata: dict) -> dict[str, float]:
    test = metadata["test_metrics"]
    rules = metadata["baseline_rules_test_metrics"]
    metrics = {
        "test_accuracy": test["accuracy"],
        "test_macro_f1": test["macro_f1"],
        "rules_accuracy": rules["accuracy"],
        "rules_macro_f1": rules["macro_f1"],
    }
    for label, values in test["per_class"].items():
        metrics[f"f1_{label.lower()}"] = values["f1"]
    for c_value, f1 in metadata["validation_macro_f1_by_C"].items():
        metrics[f"validation_f1_C_{c_value}"] = f1
    return metrics


def log_run(metadata: dict, model_dir: Path, tracking_uri: str | None = None) -> str:
    """Record one training run and return its MLflow run id."""
    mlflow.set_tracking_uri(tracking_uri or DEFAULT_TRACKING_URI)
    mlflow.set_experiment(EXPERIMENT)

    hyper = metadata["hyperparameters"]
    data = metadata["data"]
    with mlflow.start_run(run_name=metadata["version"]) as run:
        mlflow.log_params({
            "C": hyper["C"],
            "ngram_range": str(tuple(hyper["ngram_range"])),
            "min_df": hyper["min_df"],
            "seed": hyper["seed"],
            "train_examples": data["train_examples"],
            "test_examples": data["test_examples"],
            "train_sha256": data["train_sha256"][:12],
            "test_sha256": data["test_sha256"][:12],
            "terms": metadata["model_file"]["terms"],
        })
        mlflow.log_metrics(_flat_metrics(metadata))
        mlflow.set_tags({
            "model_version": metadata["version"],
            "model_type": metadata["model_type"],
            "model_sha256": metadata["model_file"]["sha256"][:12],
        })
        mlflow.log_artifact(str(Path(model_dir) / "model.json"))
        mlflow.log_artifact(str(Path(model_dir) / "metadata.json"))
        return run.info.run_id


def list_runs(tracking_uri: str | None = None) -> list[dict]:
    """All recorded runs, newest first, as plain dicts."""
    mlflow.set_tracking_uri(tracking_uri or DEFAULT_TRACKING_URI)
    experiment = mlflow.get_experiment_by_name(EXPERIMENT)
    if experiment is None:
        return []
    client = mlflow.MlflowClient()
    found, token = [], None
    while True:  # one page holds at most 1000 runs, so keep asking for more
        page = client.search_runs(
            experiment_ids=[experiment.experiment_id],
            order_by=["attributes.start_time DESC"],
            page_token=token,
        )
        found.extend(page)
        token = page.token
        if not token:
            break
    runs = []
    for run in found:
        metrics, params = run.data.metrics, run.data.params
        runs.append({
            "run_id": run.info.run_id,
            "version": run.data.tags.get("model_version"),
            "C": params.get("C"),
            "train_examples": params.get("train_examples"),
            "accuracy": metrics.get("test_accuracy"),
            "macro_f1": metrics.get("test_macro_f1"),
        })
    return runs


def render_runs(runs: list[dict]) -> str:
    if not runs:
        return "No runs recorded yet. Run: python -m ml.train --track"
    best = max(r["macro_f1"] for r in runs)
    header = (
        f"{'run':<10} {'model version':<20} {'C':>6} {'train':>6} "
        f"{'accuracy':>9} {'macro F1':>9}"
    )
    lines = [header]
    for run in runs:
        mark = "  <- best" if run["macro_f1"] == best else ""
        lines.append(
            f"{run['run_id'][:8]:<10} {str(run['version']):<20} {run['C']:>6} "
            f"{run['train_examples']:>6} {run['accuracy']:>9.2%} "
            f"{run['macro_f1']:>9.2%}{mark}"
        )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    uri = (argv or sys.argv[1:] or [None])[0]
    print(render_runs(list_runs(uri)))
    return 0
