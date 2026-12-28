# ACRUX

> **A**uditable **C**loud-agnostic **R**untime for **U**nified e**X**periments

Plataforma Interna de IA (IDP) declarativa, auditável e portável para gerenciar o ciclo de vida completo de **ML Clássico**, **LLMs / Agentes**, **Arquiteturas Artesanais (PyTorch)** e **Pipelines Mistas** (ex.: classificador binário alimentando uma LLM) — projetada para rodar sem alterações de código tanto em **macOS (Apple Silicon / ARM64)** quanto em **Windows + WSL2 (x86_64 + GPU NVIDIA)**.

---

## Principais Recursos

* **Project-as-Code:** cada projeto declara seus requisitos em `platform.yaml`, sem expor manifestos Kubernetes ou Terraform ao pesquisador.
* **Persistência & Linhagem no MinIO (S3-compatível):**
  * `acrux-datasets`: versionamento de datasets de treino (`train.json`, `train.pt`).
  * `acrux-artifacts`: armazenamento seguro de modelos (`ONNX`, `safetensors`) e históricos/predições.
  * `acrux-audit`: arquivamento imutável dos payloads JSON de entrada/saída de inferência, vinculados ao `trace_id`.
* **Verificação de Integridade (SHA-256):** `platform/storage.py` calcula o hash no upload, mantém o `platform/artifact_manifest.json` e valida os bytes no download (`download_and_verify`) antes de carregar qualquer modelo.
* **Auditoria Ponta a Ponta:** cada execução da pipeline propaga um `trace_id` único entre o MinIO e o **PostgreSQL** (`platform/audit_logger.py`).
* **Evaluation-as-Code:** templates de métricas desacoplados em `platform/eval_templates/` (`binary_classification_v1`, `reconstruction_v1`).
* **Portabilidade & Segurança:** cluster local de 3 nós via **Kind** (`control-plane`, `worker-cpu`, `worker-gpu`), perfis em `infra/envs/`, namespaces isolados e formatos seguros de serialização (`ONNX` e `safetensors`).

---

## Estrutura do Repositório

```text
ACRUX/
├── ARCHITECTURE.md                  # Documento guia de arquitetura e decisões técnicas
├── README.md
├── requirements.txt
├── infra/
│   ├── kind/
│   │   └── cluster-3nodes.yaml      # Cluster local de 3 nós (control-plane, worker-cpu, worker-gpu)
│   ├── envs/
│   │   ├── mac-arm64.yaml           # Perfil de execução para macOS (ARM64)
│   │   └── wsl2-cuda.yaml           # Perfil de execução para Windows + WSL2 (CUDA)
│   └── manifests/
│       ├── 01-minio.yaml            # Object Storage S3-compatível (acrux-system)
│       ├── 02-postgres.yaml         # Banco de metadados e auditoria
│       ├── 03-mlflow.yaml           # Tracking de experimentos
│       └── 05-security-hardening.yaml
├── platform/
│   ├── storage.py                   # Interface S3/MinIO + SHA-256 + helpers dos 3 buckets
│   ├── audit_logger.py              # Schema e logging de inferências no PostgreSQL
│   ├── artifact_manifest.json       # Manifesto central de URIs S3 e hashes SHA-256
│   ├── gateway.py                   # Gateway de inferência e propagação de trace_id
│   ├── runner.py                    # Orquestrador que lê platform.yaml
│   ├── requirements.txt
│   └── eval_templates/
│       ├── binary_classification_v1.py
│       └── reconstruction_v1.py
└── projects/
    ├── 01-ml-classico/              # Classificador tabular (ONNX) + dataset versionado
    ├── 02-llm-agent/                # Agente LLM (Ollama) + prompts versionados
    ├── 03-pytorch-custom/           # Autoencoder PyTorch (safetensors) + dataset versionado
    └── 04-pipeline-mista/           # Classificador (CPU/ONNX) -> Explainer (Ollama) + Auditoria
```

---

## Como Executar

### 1. Ambiente virtual e dependências

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -r platform/requirements.txt
```

### 2. Variáveis de ambiente e port-forwards

Com o cluster Kubernetes em execução no namespace `acrux-system`:

```bash
export MINIO_ENDPOINT="http://localhost:9000"
export MINIO_ACCESS_KEY="acruxadmin"
export MINIO_SECRET_KEY="acruxsecret123"

kubectl port-forward -n acrux-system svc/minio 9000:9000 > /dev/null 2>&1 &
kubectl port-forward -n acrux-system svc/postgres 5432:5432 > /dev/null 2>&1 &
```

### 3. Treinar modelos (upload de datasets e artefatos no MinIO)

```bash
python projects/01-ml-classico/src/train.py
python projects/03-pytorch-custom/src/train.py
```

Ambos os scripts enviam o dataset para `s3://acrux-datasets/...`, os artefatos/métricas para `s3://acrux-artifacts/...` e atualizam `platform/artifact_manifest.json` com os respectivos hashes **SHA-256**.

### 4. Executar a pipeline mista (download verificado + auditoria MinIO/PostgreSQL)

```bash
python projects/04-pipeline-mista/src/run_pipeline.py
```

Fluxo executado automaticamente:
1. Baixa `classifier.onnx` de `s3://acrux-artifacts/01-ml-classico/v1/classifier.onnx` e valida o **SHA-256**.
2. Executa a **Etapa 1 (`classifier`)** e salva o payload em `s3://acrux-audit/04-pipeline-mista/<trace_id>/classifier.json`.
3. Executa a **Etapa 2 (`explainer`)** via **Ollama (`llama3.2:3b`)** e salva o payload em `s3://acrux-audit/04-pipeline-mista/<trace_id>/explainer.json`.
4. Registra e vincula ambas as etapas no **PostgreSQL** sob o mesmo `trace_id`.

### 5. Verificar conteúdo dos buckets no MinIO

```bash
python3 - << 'EOF'
import sys
from pathlib import Path
sys.path.insert(0, str(Path("platform").resolve()))
from storage import get_s3_client

s3 = get_s3_client()
for bucket in ["acrux-datasets", "acrux-artifacts", "acrux-audit"]:
    print(f"\n=== Bucket: {bucket} ===")
    objs = s3.list_objects_v2(Bucket=bucket).get("Contents", [])
    if not objs:
        print("  (vazio)")
    for obj in objs:
        print(f"  - s3://{bucket}/{obj['Key']} ({obj['Size']} bytes)")
EOF
```

---

## Arquitetura e Segurança

Para o detalhamento completo de decisões de design, portabilidade entre arquiteturas (`arm64` / `amd64` + CUDA), contratos de `platform.yaml` e controles de segurança (non-root, NetworkPolicies, validação Pydantic e formatos seguros de modelo), consulte [ARCHITECTURE.md](ARCHITECTURE.md).