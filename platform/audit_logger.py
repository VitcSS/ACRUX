import hashlib
import json
import os
import uuid
from datetime import datetime, timezone
from typing import Any, Optional

import psycopg2
from psycopg2.extras import Json


def get_db_connection():
    return psycopg2.connect(
        host=os.getenv("ACRUX_DB_HOST", "localhost"),
        port=int(os.getenv("ACRUX_DB_PORT", "5432")),
        dbname=os.getenv("ACRUX_DB_NAME", "acrux_db"),
        user=os.getenv("ACRUX_DB_USER", "acrux"),
        password=os.getenv("ACRUX_DB_PASSWORD", "acruxsecret123"),
    )


def init_audit_schema() -> None:
    """Cria a tabela de auditoria de inferências e execuções se não existir."""
    ddl = """
    CREATE TABLE IF NOT EXISTS inference_audit_log (
        id BIGSERIAL PRIMARY KEY,
        trace_id UUID NOT NULL,
        step_name VARCHAR(120) NOT NULL,
        project VARCHAR(120) NOT NULL,
        model_version VARCHAR(120) NOT NULL,
        prompt_version VARCHAR(120),
        input_payload JSONB NOT NULL,
        output_payload JSONB NOT NULL,
        input_sha256 CHAR(64) NOT NULL,
        latency_ms DOUBLE PRECISION NOT NULL,
        node_arch VARCHAR(64),
        created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
    );
    CREATE INDEX IF NOT EXISTS idx_audit_trace_id ON inference_audit_log(trace_id);
    """
    with get_db_connection() as conn:
        with conn.cursor() as cur:
            cur.execute(ddl)
        conn.commit()


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_file_sha256(path: str, expected_sha256: str) -> bool:
    actual = sha256_file(path)
    if actual != expected_sha256:
        raise ValueError(
            f"Falha de integridade SHA-256 em {path}: esperado={expected_sha256}, obtido={actual}"
        )
    return True


def log_inference_event(
    *,
    trace_id: Optional[str],
    project: str,
    step_name: str,
    model_version: str,
    input_payload: dict[str, Any],
    output_payload: dict[str, Any],
    latency_ms: float,
    prompt_version: Optional[str] = None,
    node_arch: Optional[str] = None,
) -> str:
    """Grava o evento de inferência no PostgreSQL e retorna o trace_id utilizado."""
    tid = trace_id or str(uuid.uuid4())
    canonical_input = json.dumps(input_payload, sort_keys=True, ensure_ascii=False).encode("utf-8")
    input_hash = sha256_bytes(canonical_input)

    sql = """
    INSERT INTO inference_audit_log (
        trace_id, step_name, project, model_version, prompt_version,
        input_payload, output_payload, input_sha256, latency_ms, node_arch, created_at
    ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s);
    """
    with get_db_connection() as conn:
        with conn.cursor() as cur:
            cur.execute(
                sql,
                (
                    tid,
                    step_name,
                    project,
                    model_version,
                    prompt_version,
                    Json(input_payload),
                    Json(output_payload),
                    input_hash,
                    latency_ms,
                    node_arch,
                    datetime.now(timezone.utc),
                ),
            )
        conn.commit()
    return tid