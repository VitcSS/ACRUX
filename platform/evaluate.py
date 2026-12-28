import importlib.util
import sys
from pathlib import Path

import yaml

ROOT_DIR = Path(__file__).resolve().parent.parent
PLATFORM_DIR = Path(__file__).resolve().parent

sys.path.insert(0, str(PLATFORM_DIR))
from tracking import log_evaluation_metrics


def _load_module(module_name: str, file_path: Path):
    spec = importlib.util.spec_from_file_location(module_name, file_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Não foi possível carregar {file_path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _load_eval_config(project_dir: Path) -> tuple[dict, list]:
    """Lê evaluation.overrides e custom_metrics do platform.yaml do projeto."""
    cfg_path = project_dir / "platform.yaml"
    if not cfg_path.exists():
        return {}, []

    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}
    eval_cfg = cfg.get("evaluation", {}) or {}
    overrides = eval_cfg.get("overrides", {}) or {}
    raw_custom = overrides.get("custom_metrics", []) or []

    # Resolve entrypoints relativos à pasta do projeto (ex.: src/metrics.py:calc_business_cost)
    resolved_custom = []
    for cm in raw_custom:
        ep = cm.get("entrypoint", "")
        if ":" in ep:
            rel_file, func_name = ep.split(":", 1)
            candidate_root = (ROOT_DIR / rel_file).resolve()
            candidate_proj = (project_dir / rel_file).resolve()
            abs_file = str(candidate_root if candidate_root.exists() else candidate_proj)
            resolved_custom.append({"name": cm["name"], "entrypoint": f"{abs_file}:{func_name}"})

    return overrides, resolved_custom


def _split_metrics_and_tags(raw_result: dict) -> tuple[dict[str, float], dict[str, str]]:
    """Separa valores numéricos (métricas no MLflow) de metadados string (tags)."""
    numeric_metrics: dict[str, float] = {}
    tags: dict[str, str] = {}

    for k, v in raw_result.items():
        # Normaliza ":" para "_" caso o MLflow/UI prefira chaves sem dois-pontos
        clean_key = k.replace(":", "_")
        if isinstance(v, bool):
            tags[clean_key] = str(v).lower()
            numeric_metrics[clean_key] = 1.0 if v else 0.0
        elif isinstance(v, (int, float)):
            numeric_metrics[clean_key] = float(v)
        else:
            tags[clean_key] = str(v)

    return numeric_metrics, tags


def eval_01_ml_classico() -> None:
    project_dir = ROOT_DIR / "projects" / "01-ml-classico"
    preds_path = project_dir / "outputs" / "predictions.json"
    if not preds_path.exists():
        print(f"[SKIP] {preds_path} não encontrado.")
        return

    overrides, custom_metrics = _load_eval_config(project_dir)
    threshold = float(overrides.get("threshold", 0.5))

    tpl_mod = _load_module(
        "binary_classification_v1",
        PLATFORM_DIR / "eval_templates" / "binary_classification_v1.py",
    )
    raw_result = tpl_mod.evaluate(
        predictions_path=str(preds_path),
        threshold=threshold,
        custom_metrics=custom_metrics,
    )

    metrics, tags = _split_metrics_and_tags(raw_result)
    tags["project"] = "01-ml-classico"

    log_evaluation_metrics(
        experiment_name="acrux-01-ml-classico",
        run_name="eval-binary_classification_v1",
        metrics=metrics,
        metric_version="v1",
        tags=tags,
    )


def eval_03_pytorch_custom() -> None:
    project_dir = ROOT_DIR / "projects" / "03-pytorch-custom"
    history_path = project_dir / "outputs" / "loss_history.json"
    if not history_path.exists():
        print(f"[SKIP] {history_path} não encontrado.")
        return

    overrides, custom_metrics = _load_eval_config(project_dir)
    max_final_loss = overrides.get("max_final_loss")
    if max_final_loss is not None:
        max_final_loss = float(max_final_loss)

    tpl_mod = _load_module(
        "reconstruction_v1",
        PLATFORM_DIR / "eval_templates" / "reconstruction_v1.py",
    )
    raw_result = tpl_mod.evaluate(
        history_path=str(history_path),
        max_final_loss=max_final_loss,
        custom_metrics=custom_metrics,
    )

    metrics, tags = _split_metrics_and_tags(raw_result)
    tags["project"] = "03-pytorch-custom"

    log_evaluation_metrics(
        experiment_name="acrux-03-pytorch-custom",
        run_name="eval-reconstruction_v1",
        metrics=metrics,
        metric_version="v1",
        tags=tags,
    )


if __name__ == "__main__":
    eval_01_ml_classico()
    eval_03_pytorch_custom()
