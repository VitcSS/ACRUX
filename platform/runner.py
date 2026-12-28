import argparse
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import yaml

ROOT_DIR = Path(__file__).resolve().parent.parent
ENVS_DIR = ROOT_DIR / "infra" / "envs"


def _load_yaml(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    return yaml.safe_load(path.read_text(encoding="utf-8")) or {}


def resolve_env_profile(profile_arg: str | None = None) -> tuple[str, dict[str, Any]]:
    """Resolve o perfil de ambiente (mac-arm64 ou wsl2-cuda) a partir do argumento ou env."""
    if profile_arg:
        name = profile_arg.replace(".yaml", "")
    else:
        env_var = os.getenv("ACRUX_ENV_PROFILE", "").strip()
        if env_var:
            name = env_var.replace(".yaml", "")
        else:
            machine = os.uname().machine.lower() if hasattr(os, "uname") else ""
            has_nvidia = Path("/proc/driver/nvidia/version").exists()
            if has_nvidia:
                name = "wsl2-cuda"
            elif "arm" in machine or "aarch64" in machine:
                name = "mac-arm64"
            else:
                name = "wsl2-cuda"

    env_path = ENVS_DIR / f"{name}.yaml"
    return name, _load_yaml(env_path)


def build_k8s_job_manifest(
    project_name: str,
    stage: dict[str, Any],
    env_name: str,
    env_cfg: dict[str, Any],
    image: str,
) -> dict[str, Any]:
    """Traduz um estágio do platform.yaml + perfil de ambiente em um manifesto K8s Job."""
    stage_name = str(stage.get("name", "job")).replace("_", "-")
    entrypoint = str(stage.get("entrypoint", "src/train.py"))
    compute = stage.get("compute", {}) or {}
    profile = str(compute.get("profile", "cpu-medium"))

    profile_map = (env_cfg.get("profiles", {}) or {}).get(profile, {}) or {}
    node_selector = (
        profile_map.get("nodeSelector")
        or profile_map.get("node_selector")
        or {}
    )
    resources_cfg = profile_map.get("resources", {}) or {}
    raw_limits = resources_cfg.get("limits") or {}
    raw_requests = resources_cfg.get("requests") or {}

    limits: dict[str, str] = {
        "cpu": str(raw_limits.get("cpu", resources_cfg.get("cpu_limit", "2"))),
        "memory": str(raw_limits.get("memory", resources_cfg.get("memory_limit", "4Gi"))),
    }
    requests: dict[str, str] = {
        "cpu": str(raw_requests.get("cpu", resources_cfg.get("cpu_request", "1"))),
        "memory": str(raw_requests.get("memory", resources_cfg.get("memory_request", "2Gi"))),
    }
    if "nvidia.com/gpu" in raw_limits:
        limits["nvidia.com/gpu"] = str(raw_limits["nvidia.com/gpu"])
    if "nvidia.com/gpu" in raw_requests:
        requests["nvidia.com/gpu"] = str(raw_requests["nvidia.com/gpu"])

    gpu_limit = profile_map.get("gpu_limit", 0)
    if gpu_limit and int(gpu_limit) > 0 and "nvidia.com/gpu" not in limits:
        limits["nvidia.com/gpu"] = str(int(gpu_limit))

    llm_backend = profile_map.get("llm_backend") or {}
    extra_env = [
        {"name": "ACRUX_ENV_PROFILE", "value": env_name},
        {"name": "ACRUX_PROJECT", "value": project_name},
        {"name": "ACRUX_COMPUTE_PROFILE", "value": profile},
    ]
    if llm_backend.get("type"):
        extra_env.append({"name": "ACRUX_LLM_BACKEND", "value": str(llm_backend["type"])})
    if llm_backend.get("endpoint"):
        extra_env.append({"name": "ACRUX_LLM_ENDPOINT", "value": str(llm_backend["endpoint"])})

    namespace = f"acrux-{project_name}"
    job_name = f"acrux-{project_name}-{stage_name}"[:63].rstrip("-")

    return {
        "apiVersion": "batch/v1",
        "kind": "Job",
        "metadata": {
            "name": job_name,
            "namespace": namespace,
            "labels": {
                "app.kubernetes.io/part-of": "acrux",
                "acrux.io/project": project_name,
                "acrux.io/stage": stage_name,
                "acrux.io/env-profile": env_name,
            },
        },
        "spec": {
            "backoffLimit": 1,
            "template": {
                "metadata": {
                    "labels": {
                        "acrux.io/project": project_name,
                        "acrux.io/stage": stage_name,
                    }
                },
                "spec": {
                    "restartPolicy": "Never",
                    "securityContext": {
                        "runAsNonRoot": True,
                        "seccompProfile": {"type": "RuntimeDefault"},
                    },
                    "nodeSelector": node_selector,
                    "containers": [
                        {
                            "name": stage_name,
                            "image": image,
                            "command": ["python", entrypoint],
                            "env": extra_env,
                            "resources": {
                                "requests": requests,
                                "limits": limits,
                            },
                            "securityContext": {
                                "allowPrivilegeEscalation": False,
                                "readOnlyRootFilesystem": True,
                            },
                            "volumeMounts": [
                                {"name": "tmp-work", "mountPath": "/tmp"}
                            ],
                        }
                    ],
                    "volumes": [
                        {"name": "tmp-work", "emptyDir": {}}
                    ],
                },
            },
        },
    }


def dispatch_project(
    project_dir: Path,
    env_profile: str | None = None,
    dry_run: bool = True,
    out_dir: Path | None = None,
) -> list[Path]:
    cfg = _load_yaml(project_dir / "platform.yaml")
    if not cfg:
        raise FileNotFoundError(f"platform.yaml não encontrado ou vazio em {project_dir}")

    project_name = str(cfg.get("project", project_dir.name))
    env_name, env_cfg = resolve_env_profile(env_profile)
    default_image = str(
        env_cfg.get("default_image", "ghcr.io/acrux/worker:latest")
    )

    stages = cfg.get("stages") or []
    if not stages:
        entrypoint = cfg.get("entrypoint", "src/run.py")
        compute = cfg.get("compute", {}) or {}
        stages = [{"name": "default", "entrypoint": entrypoint, "compute": compute}]

    target_out = out_dir or (ROOT_DIR / "artifacts" / "k8s-jobs" / project_name)
    target_out.mkdir(parents=True, exist_ok=True)

    generated_files: list[Path] = []
    for stage in stages:
        manifest = build_k8s_job_manifest(
            project_name=project_name,
            stage=stage,
            env_name=env_name,
            env_cfg=env_cfg,
            image=default_image,
        )
        stage_name = str(stage.get("name", "job"))
        out_file = target_out / f"{stage_name}-{env_name}.yaml"
        out_file.write_text(yaml.safe_dump(manifest, sort_keys=False), encoding="utf-8")
        generated_files.append(out_file)

        if not dry_run:
            cmd = ["kubectl", "apply", "-f", str(out_file)]
            print(f"[K8S APPLY] {' '.join(cmd)}")
            subprocess.run(cmd, check=True)
        else:
            print(f"[DRY-RUN] Manifesto gerado ({env_name}): {out_file}")

    return generated_files


def main() -> int:
    parser = argparse.ArgumentParser(description="ACRUX Runner (YAML -> K8s Jobs / Dry-Run)")
    parser.add_argument(
        "--project",
        required=True,
        help="Caminho do projeto (ex.: projects/04-pipeline-mista)",
    )
    parser.add_argument(
        "--env-profile",
        choices=["mac-arm64", "wsl2-cuda"],
        default=None,
        help="Sobrescreve o perfil de ambiente em infra/envs/",
    )
    parser.add_argument(
        "--apply",
        action="store_true",
        help="Aplica os Jobs no cluster via kubectl apply (padrão é dry-run)",
    )
    args = parser.parse_args()

    project_dir = (ROOT_DIR / args.project).resolve() if not Path(args.project).is_absolute() else Path(args.project)
    dispatch_project(
        project_dir=project_dir,
        env_profile=args.env_profile,
        dry_run=not args.apply,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
