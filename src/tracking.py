"""MLflow setup: local SQLite store with artifacts kept inside the repo."""
import mlflow

from config import MLFLOW_URI, MLFLOW_ARTIFACTS, MLFLOW_EXPERIMENT


def start():
    mlflow.set_tracking_uri(MLFLOW_URI)
    if mlflow.get_experiment_by_name(MLFLOW_EXPERIMENT) is None:
        mlflow.create_experiment(MLFLOW_EXPERIMENT, artifact_location=MLFLOW_ARTIFACTS)
    mlflow.set_experiment(MLFLOW_EXPERIMENT)
