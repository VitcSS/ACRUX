import json
import os
import platform
import sys
import time
import uuid
from pathlib import Path

import numpy as np
import onnxruntime as ort

# Permite importar platform/audit_logger.py e projects/02-llm-agent/src/run.py
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "platform"))
sys.path.insert(0, str(ROOT / "projects" / "02-llm-agent" / "src"))

from audit_logger import init_audit_schema, log_inference_event, verify_file_sha256
from storage import download_and_verify, log_payload_to_minio
from run import generate_explanation


def run_classifier_onnx(features: list[float]) -> tuple[float, float]:
    rel_model_path = "projects/01-ml-classico/outputs/classifier.onnx"
    model_path = ROOT / rel_model_path
    manifest_path = ROOT / "platform" / "artifact_manifest.json"
    if manifest_path.exists():
        entry = json.loads(manifest_path.read_text(encoding="utf-8")).get(rel_model_path)
        if isinstance(entry, dict):
            s3_uri = entry.get("s3_uri")
            expected = entry.get("sha256")
            if s3_uri:
                cache_path = ROOT / "platform" / ".cache" / "classifier.onnx"
                try:
                    model_path = download_and_verify(s3_uri, cache_path, expected_sha256=expected)
                    print(f"[MinIO + Security] Baixado e SHA-256 verificado de {s3_uri}")
                except Exception as exc:
                    print(f"[WARN] Falha ao baixar do MinIO ({exc}); usando fallback local.")
                    if expected:
                        verify_file_sha256(str(model_path), expected)
                        print(f"[Security] Integridade SHA-256 verificada localmente para {rel_model_path}")
        elif isinstance(entry, str):
            verify_file_sha256(str(model_path), entry)
            print(f"[Security] Integridade SHA-256 verificada para {rel_model_path}")
    start = time.perf_counter()
    sess = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
    input_name = sess.get_inputs()[0].name
    x = np.array([features], dtype=np.float32)
    outputs = sess.run(None, {input_name: x})
    # Saída 1 do skl2onnx RandomForest é a lista/array de probabilidades por classe
    prob_fraude = float(outputs[1][0][1])
    latency_ms = round((time.perf_counter() - start) * 1000, 3)
    return prob_fraude, latency_ms


def main():
    threshold = float(os.getenv("ACRUX_RISK_THRESHOLD", "0.30"))
    trace_id = str(uuid.uuid4())
    sample_features = [1.5, -0.4, 2.1, 0.8, -1.2, 0.9, 1.3, -0.5, 0.7, 2.0]
    top_features = ["valor_acima_da_media", "novo_dispositivo"]

    print(f"[04-pipeline-mista] trace_id={trace_id}")

    try:
        init_audit_schema()
        audit_enabled = True
    except Exception as exc:
        audit_enabled = False
        print(f"[WARN] Auditoria Postgres indisponível (verifique port-forward 5432): {exc}")

    # Etapa 1: ML Clássico (ONNX em CPU)
    prob, clf_latency = run_classifier_onnx(sample_features)
    prediction = "alto_risco" if prob >= threshold else "baixo_risco"
    clf_output = {
        "prediction": prediction,
        "probability": round(prob, 4),
        "threshold": threshold,
        "top_features": top_features,
    }
    try:
        a1 = log_payload_to_minio(trace_id, "04-pipeline-mista", "classifier", {"features": sample_features}, clf_output)
        clf_output["audit_s3_uri"] = a1["s3_uri"]
        print(f"[MinIO Audit] Etapa 1 salva em {a1['s3_uri']}")
    except Exception as exc:
        print(f"[WARN] Audit MinIO Etapa 1 falhou: {exc}")
    print(f"[Etapa 1 - classifier] {json.dumps(clf_output, ensure_ascii=False)} ({clf_latency} ms)")

    if audit_enabled:
        log_inference_event(
            trace_id=trace_id,
            project="04-pipeline-mista",
            step_name="classifier",
            model_version="onnx-v1",
            input_payload={"features": sample_features},
            output_payload=clf_output,
            latency_ms=clf_latency,
            node_arch=platform.machine(),
        )

    # Ponte lógica / Roteamento condicional
    if prob < threshold:
        print("[Roteamento] Risco abaixo do threshold — LLM não acionada (economia de GPU).")
        return

    # Etapa 2: LLM Explainer (Ollama em GPU / fallback)
    llm_result = generate_explanation(
        probability=prob,
        prediction=prediction,
        top_features=top_features,
        model=os.getenv("ACRUX_LLM_MODEL", "llama3.2:3b"),
        prompt_version="explainer_v1",
    )
    print(f"[Etapa 2 - explainer] {json.dumps(llm_result, indent=2, ensure_ascii=False)}")
    try:
        a2 = log_payload_to_minio(trace_id, "04-pipeline-mista", "explainer", clf_output, llm_result["output"])
        llm_result["output"]["audit_s3_uri"] = a2["s3_uri"]
        print(f"[MinIO Audit] Etapa 2 salva em {a2['s3_uri']}")
    except Exception as exc:
        print(f"[WARN] Audit MinIO Etapa 2 falhou: {exc}")

    if audit_enabled:
        log_inference_event(
            trace_id=trace_id,
            project="04-pipeline-mista",
            step_name="explainer",
            model_version=llm_result["model"],
            prompt_version=llm_result["prompt_version"],
            input_payload=clf_output,
            output_payload=llm_result["output"],
            latency_ms=llm_result["latency_ms"],
            node_arch=platform.machine(),
        )
        print(f"[Auditoria] Etapas 'classifier' e 'explainer' vinculadas no PostgreSQL com trace_id={trace_id}")


if __name__ == "__main__":
    main()