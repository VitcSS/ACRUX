import os
from contextlib import contextmanager
from typing import Any

MLFLOW_TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000")


def _get_mlflow():
    import mlflow
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    return mlflow


@contextmanager
def start_run_safe(experiment_name: str, run_name: str, tags: dict[str, str] | None = None):
    """Inicia um run no MLflow com fallback gracioso caso o servidor esteja offline."""
    try:
        mlflow = _get_mlflow()
        mlflow.set_experiment(experiment_name)
        with mlflow.start_run(run_name=run_name, tags=tags or {}) as run:
            yield (mlflow, run)
    except Exception as exc:
        print(f"[WARN] MLflow indisponível em {MLFLOW_TRACKING_URI}: {exc}")
        yield (None, None)


def log_lineage(
    mlflow_mod: Any,
    dataset_info: dict | None = None,
    artifact_infos: list[dict] | None = None,
    params: dict[str, Any] | None = None,
    metrics: dict[str, float] | None = None,
) -> None:
    """Registra parâmetros, métricas e linhagem (S3 URI + SHA-256 do MinIO) no MLflow."""
    if mlflow_mod is None:
        return
    if params:
        mlflow_mod.log_params(params)
    if metrics:
        mlflow_mod.log_metrics(metrics)
    if dataset_info:
        mlflow_mod.set_tag("dataset_s3_uri", dataset_info.get("s3_uri", ""))
        mlflow_mod.set_tag("dataset_sha256", dataset_info.get("sha256", ""))
    for i, info in enumerate(artifact_infos or []):
        mlflow_mod.set_tag(f"artifact_{i}_s3_uri", info.get("s3_uri", ""))
        mlflow_mod.set_tag(f"artifact_{i}_sha256", info.get("sha256", ""))


def log_evaluation_metrics(
    experiment_name: str,
    run_name: str,
    metrics: dict[str, float],
    metric_version: str = "v1",
    tags: dict[str, str] | None = None,
) -> None:
    """Registra métricas calculadas pelo Avaliador da Plataforma no MLflow."""
    try:
        mlflow = _get_mlflow()
        mlflow.set_experiment(experiment_name)
        versioned_metrics = {
            f"{k}_{metric_version}" if not k.endswith(f"_{metric_version}") else k: float(v)
            for k, v in metrics.items()
            if isinstance(v, (int, float))
        }
        all_tags = {"evaluation_source": "platform_eval_template", "metric_version": metric_version}
        if tags:
            all_tags.update(tags)

        with mlflow.start_run(run_name=run_name, tags=all_tags):
            mlflow.log_metrics(versioned_metrics)
            print(f"[MLflow Eval] Métricas registradas em '{experiment_name}' ({run_name}): {versioned_metrics}")
    except Exception as exc:
        print(f"[WARN] Falha ao registrar métricas de avaliação no MLflow: {exc}")
