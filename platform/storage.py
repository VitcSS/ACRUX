import hashlib
import json
import os
from pathlib import Path

import boto3
from botocore.client import Config
from botocore.exceptions import ClientError

MANIFEST_PATH = Path("platform/artifact_manifest.json")


def get_s3_client():
    endpoint = os.getenv("MINIO_ENDPOINT", "http://localhost:9000")
    access_key = os.getenv("MINIO_ACCESS_KEY", "minioadmin")
    secret_key = os.getenv("MINIO_SECRET_KEY", "minioadmin")
    return boto3.client(
        "s3",
        endpoint_url=endpoint,
        aws_access_key_id=access_key,
        aws_secret_access_key=secret_key,
        config=Config(signature_version="s3v4"),
        region_name="us-east-1",
    )


def ensure_bucket(bucket: str = "acrux-artifacts") -> None:
    s3 = get_s3_client()
    try:
        s3.head_bucket(Bucket=bucket)
    except ClientError:
        s3.create_bucket(Bucket=bucket)


def compute_sha256(file_path: Path) -> str:
    return hashlib.sha256(file_path.read_bytes()).hexdigest()


def upload_artifact(
    local_path: str | Path,
    object_key: str,
    bucket: str = "acrux-artifacts",
    update_manifest: bool = True,
) -> dict:
    """Envia um arquivo para o MinIO, calcula SHA-256 e atualiza o artifact_manifest.json."""
    path = Path(local_path)
    sha256 = compute_sha256(path)
    s3_uri = f"s3://{bucket}/{object_key}"

    ensure_bucket(bucket)
    s3 = get_s3_client()
    s3.upload_file(
        str(path),
        bucket,
        object_key,
        ExtraArgs={"Metadata": {"sha256": sha256}},
    )

    if update_manifest:
        MANIFEST_PATH.parent.mkdir(parents=True, exist_ok=True)
        manifest = {}
        if MANIFEST_PATH.exists():
            manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
        manifest[str(path.as_posix())] = {"sha256": sha256, "s3_uri": s3_uri}
        MANIFEST_PATH.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    return {"s3_uri": s3_uri, "sha256": sha256}


def download_and_verify(
    s3_uri: str,
    dest_path: str | Path,
    expected_sha256: str | None = None,
) -> Path:
    """Baixa um artefato do MinIO (s3://bucket/key) e valida o SHA-256 antes do uso."""
    assert s3_uri.startswith("s3://"), f"URI inválida: {s3_uri}"
    bucket, key = s3_uri[5:].split("/", 1)
    dest = Path(dest_path)
    dest.parent.mkdir(parents=True, exist_ok=True)

    s3 = get_s3_client()
    s3.download_file(bucket, key, str(dest))

    actual_sha = compute_sha256(dest)
    if expected_sha256 and actual_sha != expected_sha256:
        dest.unlink(missing_ok=True)
        raise ValueError(
            f"[SECURITY] Falha na verificação SHA-256 para {s3_uri}: "
            f"esperado={expected_sha256}, obtido={actual_sha}"
        )
    return dest


def upload_dataset_version(
    local_path: str | Path,
    project: str,
    dataset_name: str,
    version: str = "v1.0",
    bucket: str = "acrux-datasets",
) -> dict:
    """Salva o dataset bruto/processado no MinIO de forma imutável/versionada e retorna URI + SHA-256."""
    object_key = f"{project}/{version}/{dataset_name}"
    return upload_artifact(
        local_path=local_path,
        object_key=object_key,
        bucket=bucket,
        update_manifest=True,
    )


def log_payload_to_minio(
    trace_id: str,
    project: str,
    step_name: str,
    input_payload: dict,
    output_payload: dict,
    bucket: str = "acrux-audit",
) -> dict:
    """Grava o par input/output da inferência em JSON no MinIO amarrado ao trace_id."""
    import tempfile

    record = {
        "trace_id": trace_id,
        "project": project,
        "step_name": step_name,
        "input_payload": input_payload,
        "output_payload": output_payload,
    }
    object_key = f"{project}/{trace_id}/{step_name}.json"

    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False, encoding="utf-8") as tmp:
        json.dump(record, tmp, ensure_ascii=False, indent=2)
        tmp_path = Path(tmp.name)

    try:
        return upload_artifact(
            local_path=tmp_path,
            object_key=object_key,
            bucket=bucket,
            update_manifest=False,
        )
    finally:
        tmp_path.unlink(missing_ok=True)
