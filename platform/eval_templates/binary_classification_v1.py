import argparse
import importlib.util
import json
import yaml
from pathlib import Path

import numpy as np
from sklearn.metrics import (
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)


def load_custom_metric(entrypoint: str):
    """Carrega uma função no formato 'caminho/arquivo.py:nome_funcao'."""
    file_path, func_name = entrypoint.split(":")
    spec = importlib.util.spec_from_file_location("custom_metric", file_path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return getattr(mod, func_name)


def evaluate(predictions_path: str, threshold: float = 0.5, custom_metrics: list | None = None) -> dict:
    data = json.loads(Path(predictions_path).read_text(encoding="utf-8"))
    y_true = np.array(data["y_true"])
    y_prob = np.array(data["y_prob"])
    y_pred = (y_prob >= threshold).astype(int)

    metrics = {
        "template": "acrux/binary_classification_v1",
        "threshold": threshold,
        "roc_auc": round(float(roc_auc_score(y_true, y_prob)), 4),
        "f1": round(float(f1_score(y_true, y_pred)), 4),
        "precision": round(float(precision_score(y_true, y_pred)), 4),
        "recall": round(float(recall_score(y_true, y_pred)), 4),
        "log_loss": round(float(log_loss(y_true, y_prob)), 4),
    }

    for cm in custom_metrics or []:
        fn = load_custom_metric(cm["entrypoint"])
        metrics[f"{cm['name']}:v1"] = fn(y_true, y_pred, y_prob)

    return metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="ACRUX Evaluation Template: binary_classification_v1")
    parser.add_argument("--predictions", required=True, help="Caminho do JSON de predições")
    parser.add_argument("--threshold", type=float, default=None, help="Sobrescreve o threshold do YAML")
    parser.add_argument("--config", help="Caminho do platform.yaml para carregar overrides e custom_metrics")
    args = parser.parse_args()

    threshold = 0.5
    custom_metrics = []

    if args.config:
        cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
        overrides = cfg.get("evaluation", {}).get("overrides", {})
        threshold = overrides.get("threshold", threshold)
        custom_metrics = overrides.get("custom_metrics", [])

    if args.threshold is not None:
        threshold = args.threshold

    result = evaluate(args.predictions, threshold=threshold, custom_metrics=custom_metrics)
    print(json.dumps(result, indent=2))