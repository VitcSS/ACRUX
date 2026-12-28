import platform
import time
import uuid
from typing import Any, Optional

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from audit_logger import init_audit_schema, log_inference_event

app = FastAPI(title="ACRUX Inference Gateway", version="0.1.0")


class InferenceRequest(BaseModel):
    trace_id: Optional[str] = Field(default=None, description="UUID único para encadear pipelines mistas")
    project: str
    step_name: str
    model_version: str
    prompt_version: Optional[str] = None
    payload: dict[str, Any]


class InferenceResponse(BaseModel):
    trace_id: str
    project: str
    step_name: str
    output: dict[str, Any]
    latency_ms: float


@app.on_event("startup")
def on_startup():
    try:
        init_audit_schema()
    except Exception as exc:
        print(f"[WARN] Não foi possível inicializar schema no startup: {exc}")


@app.get("/health")
def health():
    return {"status": "ok", "service": "acrux-gateway"}


@app.post("/v1/infer", response_model=InferenceResponse)
def infer(req: InferenceRequest):
    start = time.perf_counter()
    trace_id = req.trace_id or str(uuid.uuid4())

    # Roteamento placeholder — será conectado aos workers CPU/GPU nos projetos 01–04
    output = {
        "status": "accepted",
        "echo": req.payload,
        "routed_step": req.step_name,
    }
    latency_ms = round((time.perf_counter() - start) * 1000, 3)

    try:
        log_inference_event(
            trace_id=trace_id,
            project=req.project,
            step_name=req.step_name,
            model_version=req.model_version,
            prompt_version=req.prompt_version,
            input_payload=req.payload,
            output_payload=output,
            latency_ms=latency_ms,
            node_arch=platform.machine(),
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Erro ao gravar auditoria: {exc}")

    return InferenceResponse(
        trace_id=trace_id,
        project=req.project,
        step_name=req.step_name,
        output=output,
        latency_ms=latency_ms,
    )