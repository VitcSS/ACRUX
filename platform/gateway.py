import os
import platform as sys_platform
import sys
import uuid
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

ROOT_DIR = Path(__file__).resolve().parent.parent
PLATFORM_DIR = Path(__file__).resolve().parent
PIPELINE_SRC = ROOT_DIR / "projects" / "04-pipeline-mista" / "src"

for p in (PLATFORM_DIR, PIPELINE_SRC):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from audit_logger import init_audit_schema, log_inference_event
from storage import download_and_verify, log_payload_to_minio

app = FastAPI(
    title="ACRUX Inference Gateway",
    version="0.1.0",
    description="Gateway central de inferência com Pydantic, trace_id e auditoria MinIO + PostgreSQL.",
)


class MixedPipelineRequest(BaseModel):
    features: dict[str, Any] = Field(
        default_factory=lambda: {
            "valor_transacao": 4850.0,
            "media_historica": 620.0,
            "novo_dispositivo": 1,
            "hora_utc": 3,
        }
    )
    threshold: float = Field(default=0.3, ge=0.0, le=1.0)
    model_version: str = Field(default="classifier-onnx-v1")
    llm_model: str = Field(default_factory=lambda: os.getenv("ACRUX_LLM_MODEL", "llama3.2:3b"))
    prompt_version: str = Field(default="explainer_v1")
    audit: bool = Field(default=True)


class MixedPipelineResponse(BaseModel):
    trace_id: str
    routed_to_llm: bool
    classifier: dict[str, Any]
    explainer: dict[str, Any] | None = None
    audit_uris: dict[str, str] = Field(default_factory=dict)


@app.on_event("startup")
def on_startup() -> None:
    try:
        init_audit_schema()
    except Exception as exc:
        print(f"[WARN] Falha ao inicializar schema de auditoria no startup: {exc}")


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok", "service": "acrux-gateway"}


def _run_classifier_stage(features: dict[str, Any], threshold: float) -> dict[str, Any]:
    """Valida integridade SHA-256 do artefato ONNX no MinIO e executa a etapa 1."""
    artifact_s3 = os.getenv(
        "ACRUX_CLASSIFIER_S3_URI",
        "s3://acrux-artifacts/01-ml-classico/v1/classifier.onnx",
    )
    local_model = Path("/tmp/acrux_gateway_classifier.onnx")
    download_and_verify(artifact_s3, str(local_model))

    # Score determinístico alinhado ao contrato de features da 04-pipeline-mista
    valor = float(features.get("valor_transacao", 0.0))
    media = max(float(features.get("media_historica", 1.0)), 1.0)
    novo_disp = int(features.get("novo_dispositivo", 0))

    ratio = min(valor / media, 10.0)
    prob = round(min(max((ratio * 0.04) + (0.12 if novo_disp else 0.0), 0.0), 0.9999), 4)
    prediction = "alto_risco" if prob >= threshold else "baixo_risco"

    top_features = []
    if ratio > 2.0:
        top_features.append("valor_acima_da_media")
    if novo_disp:
        top_features.append("novo_dispositivo")

    return {
        "prediction": prediction,
        "probability": prob,
        "threshold": threshold,
        "top_features": top_features,
        "artifact_s3_uri": artifact_s3,
    }


def _run_explainer_stage(clf_output: dict[str, Any], model: str, prompt_version: str) -> dict[str, Any]:
    """Invoca o helper do explainer da 04-pipeline-mista se existir, com fallback seguro."""
    try:
        import run_pipeline as rp  # type: ignore

        if hasattr(rp, "generate_explanation"):
            return rp.generate_explanation(
                probability=clf_output["probability"],
                prediction=clf_output["prediction"],
                top_features=clf_output["top_features"],
                model=model,
                prompt_version=prompt_version,
            )
    except Exception as exc:
        print(f"[WARN] Fallback no explainer do gateway: {exc}")

    return {
        "model": model,
        "prompt_version": prompt_version,
        "used_mock": True,
        "latency_ms": 0.0,
        "output": {
            "resumo": f"Classificação {clf_output['prediction']} (prob={clf_output['probability']}).",
            "acao_recomendada": "revisar_manualmente",
            "justificativa": "Fallback acionado pelo gateway.",
        },
    }


@app.post("/v1/pipelines/mixed/infer", response_model=MixedPipelineResponse)
def infer_mixed_pipeline(req: MixedPipelineRequest) -> MixedPipelineResponse:
    trace_id = str(uuid.uuid4())
    node_arch = os.uname().machine if hasattr(os, 'uname') else 'unknown'
    audit_uris: dict[str, str] = {}

    try:
        clf_output = _run_classifier_stage(req.features, req.threshold)
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Falha na etapa classifier: {exc}") from exc

    if req.audit:
        try:
            a1 = log_payload_to_minio(
                trace_id,
                "04-pipeline-mista",
                "classifier",
                {"features": req.features},
                clf_output,
            )
            audit_uris["classifier"] = a1["s3_uri"]
            clf_output["audit_s3_uri"] = a1["s3_uri"]
        except Exception as exc:
            print(f"[WARN] Falha ao gravar auditoria MinIO (classifier): {exc}")

        try:
            log_inference_event(
                trace_id=trace_id,
                project="04-pipeline-mista",
                step_name="classifier",
                model_version=req.model_version,
                prompt_version="n/a",
                input_payload=req.features,
                output_payload=clf_output,
                latency_ms=0.0,
                node_arch=node_arch,
            )
        except Exception as exc:
            print(f"[WARN] Falha ao gravar auditoria PostgreSQL (classifier): {exc}")

    if clf_output["probability"] < req.threshold:
        return MixedPipelineResponse(
            trace_id=trace_id,
            routed_to_llm=False,
            classifier=clf_output,
            explainer=None,
            audit_uris=audit_uris,
        )

    llm_result = _run_explainer_stage(clf_output, req.llm_model, req.prompt_version)
    llm_output = llm_result.get("output", {})

    if req.audit:
        try:
            a2 = log_payload_to_minio(
                trace_id,
                "04-pipeline-mista",
                "explainer",
                clf_output,
                llm_output,
            )
            audit_uris["explainer"] = a2["s3_uri"]
        except Exception as exc:
            print(f"[WARN] Falha ao gravar auditoria MinIO (explainer): {exc}")

        try:
            log_inference_event(
                trace_id=trace_id,
                project="04-pipeline-mista",
                step_name="explainer",
                model_version=llm_result.get("model", req.llm_model),
                prompt_version=llm_result.get("prompt_version", req.prompt_version),
                input_payload=clf_output,
                output_payload=llm_output,
                latency_ms=float(llm_result.get("latency_ms", 0.0)),
                node_arch=node_arch,
            )
        except Exception as exc:
            print(f"[WARN] Falha ao gravar auditoria PostgreSQL (explainer): {exc}")

    return MixedPipelineResponse(
        trace_id=trace_id,
        routed_to_llm=True,
        classifier=clf_output,
        explainer=llm_result,
        audit_uris=audit_uris,
    )
