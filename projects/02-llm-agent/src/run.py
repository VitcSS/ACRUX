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



# --- ACRUX_LLM_AGENT_AUDIT_HELPER ---
import os as _os
import sys as _sys
import uuid as _uuid
from pathlib import Path as _Path
from typing import Any as _Any

_ROOT = _Path(__file__).resolve().parents[3]
_PLATFORM = _ROOT / "platform"
_MIXED_SRC = _ROOT / "projects" / "04-pipeline-mista" / "src"
for _p in (_PLATFORM, _MIXED_SRC):
    if str(_p) not in _sys.path:
        _sys.path.insert(0, str(_p))

try:
    from storage import log_payload_to_minio as _log_payload_to_minio
except Exception as _exc:
    _log_payload_to_minio = None
    print(f"[WARN] storage.log_payload_to_minio indisponível: {_exc}")

try:
    from audit_logger import init_audit_schema as _init_audit_schema, log_inference_event as _log_inference_event
except Exception as _exc:
    _init_audit_schema = None
    _log_inference_event = None
    print(f"[WARN] audit_logger indisponível: {_exc}")


def audit_llm_agent_run(
    prompt: str,
    response: _Any,
    model_version: str,
    prompt_version: str = "agent_v1",
    latency_ms: float = 0.0,
    trace_id: str | None = None,
    extra_meta: dict[str, _Any] | None = None,
) -> dict[str, _Any]:
    """Grava input/output do 02-llm-agent no MinIO (acrux-audit) e PostgreSQL."""
    tid = trace_id or str(_uuid.uuid4())
    node_arch = _os.uname().machine if hasattr(_os, "uname") else "unknown"
    input_payload = {"prompt": prompt, **(extra_meta or {})}
    output_payload = response if isinstance(response, dict) else {"response": str(response)}

    audit_info: dict[str, _Any] = {"trace_id": tid}

    if _log_payload_to_minio is not None:
        try:
            minio_res = _log_payload_to_minio(
                tid,
                "02-llm-agent",
                "agent_response",
                input_payload,
                output_payload,
            )
            if isinstance(minio_res, dict) and "s3_uri" in minio_res:
                audit_info["audit_s3_uri"] = minio_res["s3_uri"]
        except Exception as exc:
            print(f"[WARN] Falha ao gravar auditoria MinIO (02-llm-agent): {exc}")

    if _log_inference_event is not None:
        try:
            if _init_audit_schema is not None:
                _init_audit_schema()
            _log_inference_event(
                trace_id=tid,
                project="02-llm-agent",
                step_name="agent_response",
                model_version=model_version,
                prompt_version=prompt_version,
                input_payload=input_payload,
                output_payload=output_payload,
                latency_ms=float(latency_ms),
                node_arch=node_arch,
            )
            audit_info["postgres_logged"] = True
        except Exception as exc:
            print(f"[WARN] Falha ao gravar auditoria PostgreSQL (02-llm-agent): {exc}")

    return audit_info



# --- ACRUX_LLM_AGENT_AUDIT_HOOK ---
def _audit_last_result(result: dict, prompt: str = ""):
    if not isinstance(result, dict):
        return
    tokens = result.get("tokens") or {}
    audit_llm_agent_run(
        prompt=prompt or result.get("prompt", ""),
        response=result.get("output", result),
        model_version=str(result.get("model", "unknown")),
        prompt_version=str(result.get("prompt_version", "explainer_v1")),
        latency_ms=float(result.get("latency_ms", 0.0)),
        extra_meta={"used_mock": result.get("used_mock"), "tokens": tokens},
    )

if __name__ == "__main__":
    result = generate_explanation(
        probability=0.92,
        prediction="alto_risco",
        top_features=["valor_acima_da_media", "novo_dispositivo"],
        model=os.getenv("ACRUX_LLM_MODEL", "llama3.2:3b"),
    )
    audit_info = audit_llm_agent_run(
        prompt=str(result.get("prompt", "fraud_explanation_request")),
        response=result,
        model_version=str(result.get("model", os.getenv("ACRUX_LLM_MODEL", "llama3.2:3b"))),
        prompt_version=str(result.get("prompt_version", "explainer_v1")),
        latency_ms=float(result.get("latency_ms", 0.0)),
        extra_meta={"used_mock": result.get("used_mock"), "tokens": result.get("tokens", {})},
    )
    payload_out = {**result, "audit": audit_info}
    print(json.dumps(payload_out, indent=2, ensure_ascii=False))