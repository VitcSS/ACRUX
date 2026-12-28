import json
import os
import time
import urllib.request
from pathlib import Path
from typing import Literal

from pydantic import BaseModel


class RiskExplanation(BaseModel):
    resumo: str
    acao_recomendada: Literal["aprovar", "revisar_manualmente", "bloquear"]
    justificativa: str


def call_ollama(prompt: str, model: str) -> tuple[str, dict]:
    ollama_url = os.getenv("OLLAMA_HOST", "http://localhost:11434").rstrip("/")
    payload = {
        "model": model,
        "prompt": prompt,
        "stream": False,
        "format": "json",
    }
    req = urllib.request.Request(
        f"{ollama_url}/api/generate",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=60) as resp:
        data = json.loads(resp.read().decode("utf-8"))
        return data["response"], {
            "prompt_eval_count": data.get("prompt_eval_count", 0),
            "eval_count": data.get("eval_count", 0),
        }


def generate_explanation(
    probability: float,
    prediction: str,
    top_features: list[str],
    model: str = "llama3.2:3b",
    prompt_version: str = "explainer_v1",
) -> dict:
    template_path = Path(f"projects/02-llm-agent/prompts/{prompt_version}.txt")
    prompt = template_path.read_text(encoding="utf-8").format(
        probability=probability,
        prediction=prediction,
        top_features=", ".join(top_features),
    )

    start = time.perf_counter()
    used_mock = False
    try:
        raw_text, token_stats = call_ollama(prompt, model)
        parsed = RiskExplanation.model_validate_json(raw_text)
    except Exception as exc:
        used_mock = True
        token_stats = {"prompt_eval_count": 0, "eval_count": 0, "fallback_reason": str(exc)}
        acao = "bloquear" if probability >= 0.85 else "revisar_manualmente"
        parsed = RiskExplanation(
            resumo=f"Transação classificada como {prediction} (score {probability:.2f}).",
            acao_recomendada=acao,
            justificativa=f"Fallback ativo (Ollama indisponível); fatores: {', '.join(top_features)}.",
        )

    latency_ms = round((time.perf_counter() - start) * 1000, 2)
    return {
        "model": model,
        "prompt_version": prompt_version,
        "used_mock": used_mock,
        "latency_ms": latency_ms,
        "tokens": token_stats,
        "output": parsed.model_dump(),
    }


if __name__ == "__main__":
    result = generate_explanation(
        probability=0.92,
        prediction="alto_risco",
        top_features=["valor_acima_da_media", "novo_dispositivo"],
        model=os.getenv("ACRUX_LLM_MODEL", "llama3.2:3b"),
    )
    print(json.dumps(result, indent=2, ensure_ascii=False))