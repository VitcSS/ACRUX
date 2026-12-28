import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from tracking import log_evaluation_metrics


def _load_json(path: str):
    p = Path(path)
    if not p.exists():
        print(f"[SKIP] {p} não encontrado.")
        return None
    return json.loads(p.read_text(encoding="utf-8"))


def eval_01_ml_classico(threshold: float = 0.5) -> None:
    data = _load_json("projects/01-ml-classico/outputs/predictions.json")
    if not isinstance(data, dict):
        return

    y_true = data.get("y_true", [])
    y_prob = data.get("y_prob", [])

    if not y_true or not y_prob or len(y_true) != len(y_prob):
        print(f"[WARN] Dados inválidos em predictions.json. Chaves: {list(data.keys())}")
        return

    y_pred = [1 if float(p) >= threshold else 0 for p in y_prob]

    tp = sum(1 for yt, yp in zip(y_true, y_pred) if yt == 1 and yp == 1)
    tn = sum(1 for yt, yp in zip(y_true, y_pred) if yt == 0 and yp == 0)
    fp = sum(1 for yt, yp in zip(y_true, y_pred) if yt == 0 and yp == 1)
    fn = sum(1 for yt, yp in zip(y_true, y_pred) if yt == 1 and yp == 0)
    total = max(len(y_true), 1)

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0

    metrics = {
        "accuracy": (tp + tn) / total,
        "precision": precision,
        "recall": recall,
        "f1_score": f1,
        "threshold": threshold,
        "samples": float(total),
    }

    log_evaluation_metrics(
        experiment_name="acrux-01-ml-classico",
        run_name="eval-binary_classification_v1",
        metrics=metrics,
        metric_version="v1",
        tags={"template": "binary_classification_v1", "project": "01-ml-classico"},
    )


def eval_03_pytorch_custom() -> None:
    data = _load_json("projects/03-pytorch-custom/outputs/loss_history.json")
    if not isinstance(data, dict):
        return

    history = data.get("history", [])
    losses = [float(item["loss"]) for item in history if isinstance(item, dict) and "loss" in item]

    if not losses:
        print(f"[WARN] Não foi possível extrair 'loss' de history em loss_history.json: {data}")
        return

    metrics = {
        "initial_loss": losses[0],
        "final_loss": losses[-1],
        "min_loss": min(losses),
        "epochs": float(len(losses)),
    }

    log_evaluation_metrics(
        experiment_name="acrux-03-pytorch-custom",
        run_name="eval-reconstruction_v1",
        metrics=metrics,
        metric_version="v1",
        tags={
            "template": "reconstruction_v1",
            "project": "03-pytorch-custom",
            "device": str(data.get("device", "unknown")),
        },
    )


if __name__ == "__main__":
    eval_01_ml_classico()
    eval_03_pytorch_custom()
