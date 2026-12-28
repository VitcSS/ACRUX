import argparse
import os
import subprocess
import uuid
from pathlib import Path
from typing import Any

import yaml

from audit_logger import sha256_file


def load_yaml(path: Path) -> dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def get_git_commit() -> str:
    try:
        return (
            subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], stderr=subprocess.DEVNULL)
            .decode("utf-8")
            .strip()
        )
    except Exception:
        return "uncommitted"


def build_k8s_job_manifest(
    project: str,
    stage: dict[str, Any],
    env_cfg: dict[str, Any],
    run_id: str,
    commit_hash: str,
    image: str = "python:3.11-slim",
) -> dict[str, Any]:
    profile_name = stage["compute"]["profile"]
    profile = env_cfg["profiles"][profile_name]

    job_name = f"acrux-{project}-{stage['name']}-{run_id}".lower().replace("_", "-")[:63]
    target_ns = f"acrux-{project}".lower().replace("_", "-")
    return {
        "apiVersion": "batch/v1",
        "kind": "Job",
        "metadata": {
            "name": job_name,
            "namespace": target_ns,
            "labels": {
                "acrux.project": project,
                "acrux.stage": stage["name"],
                "acrux.run_id": run_id,
                "acrux.commit": commit_hash,
            },
        },
        "spec": {
            "backoffLimit": 1,
            "ttlSecondsAfterFinished": 3600,
            "template": {
                "spec": {
                    "restartPolicy": "Never",
                    "nodeSelector": profile["nodeSelector"],
                    "securityContext": {"runAsNonRoot": True, "runAsUser": 1000},
                    "containers": [
                        {
                            "name": stage["name"],
                            "image": image,
                            "command": ["python", stage["entrypoint"]],
                            "resources": profile["resources"],
                            "securityContext": {
                                "readOnlyRootFilesystem": True,
                                "allowPrivilegeEscalation": False,
                            },
                            "volumeMounts": [{"name": "tmp", "mountPath": "/tmp"}],
                        }
                    ],
                    "volumes": [{"name": "tmp", "emptyDir": {}}],
                }
            },
        },
    }


def main():
    parser = argparse.ArgumentParser(description="ACRUX CLI Runner")
    parser.add_argument("manifest", help="Caminho para o platform.yaml do projeto")
    parser.add_argument(
        "--env",
        default=os.getenv("ACRUX_ENV", "infra/envs/wsl2-cuda.yaml"),
        help="Arquivo de perfil de ambiente (mac-arm64.yaml ou wsl2-cuda.yaml)",
    )
    parser.add_argument("--dry-run", action="store_true", help="Imprime o manifesto do Job sem aplicar no cluster")
    args = parser.parse_args()

    manifest_path = Path(args.manifest)
    project_cfg = load_yaml(manifest_path)
    env_cfg = load_yaml(Path(args.env))

    run_id = uuid.uuid4().hex[:8]
    commit_hash = get_git_commit()
    manifest_hash = sha256_file(str(manifest_path))

    print(f"[ACRUX] Projeto: {project_cfg['project']} | Run ID: {run_id}")
    print(f"[ACRUX] Ambiente: {env_cfg['env_name']} ({env_cfg['arch']})")
    print(f"[ACRUX] Commit: {commit_hash} | platform.yaml SHA-256: {manifest_hash}")

    for stage in project_cfg.get("stages", []):
        job = build_k8s_job_manifest(project_cfg["project"], stage, env_cfg, run_id, commit_hash)
        if args.dry_run:
            print(f"\n--- Job Manifest: {stage['name']} ---")
            print(yaml.safe_dump(job, sort_keys=False))
        else:
            from kubernetes import client, config

            config.load_kube_config()
            batch_v1 = client.BatchV1Api()
            batch_v1.create_namespaced_job(namespace=job["metadata"]["namespace"], body=job)
            print(f"[ACRUX] Job disparado: {job['metadata']['name']}")


if __name__ == "__main__":
    main()