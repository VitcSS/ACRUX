import argparse
import importlib.util
import json
from pathlib import Path

import yaml


def load_custom_metric(entrypoint: str):
    file_path, func_name = entrypoint.split(":")
    spec = importlib.util.spec_from_file_location("custom_metric", file_path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return getattr(mod, func_name)


def evaluate(history_path: str, max_final_loss: float | None = None, custom_metrics: list | None = None) -> dict:
    data = json.loads(Path(history_path).read_text(encoding="utf-8"))
    history = data.get("history", [])
    if not history:
        raise ValueError(f"Nenhum registro de época encontrado em {history_path}")

    losses = [float(item["loss"]) for item in history]
    initial_loss = losses[0]
    final_loss = losses[-1]
    best_loss = min(losses)
    improvement_pct = ((initial_loss - final_loss) / initial_loss) * 100.0 if initial_loss > 0 else 0.0

    metrics = {
        "template": "acrux/reconstruction_v1",
        "device": data.get("device", "unknown"),
        "epochs": len(history),
        "initial_loss": round(initial_loss, 5),
        "final_loss": round(final_loss, 5),
        "best_loss": round(best_loss, 5),
        "improvement_pct": round(improvement_pct, 2),
    }

    if max_final_loss is not None:
        metrics["max_final_loss_threshold"] = max_final_loss
        metrics["passed_threshold"] = final_loss <= max_final_loss

    for cm in custom_metrics or []:
        fn = load_custom_metric(cm["entrypoint"])
        metrics[f"{cm['name']}:v1"] = fn(history)

    return metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="ACRUX Evaluation Template: reconstruction_v1")
    parser.add_argument("--history", required=True, help="Caminho do JSON de histórico de loss")
    parser.add_argument("--config", help="Caminho do platform.yaml para carregar overrides e custom_metrics")
    args = parser.parse_args()

    max_final_loss = None
    custom_metrics = []

    if args.config:
        cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
        overrides = cfg.get("evaluation", {}).get("overrides", {})
        max_final_loss = overrides.get("max_final_loss", max_final_loss)
        custom_metrics = overrides.get("custom_metrics", [])

    result = evaluate(args.history, max_final_loss=max_final_loss, custom_metrics=custom_metrics)
    print(json.dumps(result, indent=2))
