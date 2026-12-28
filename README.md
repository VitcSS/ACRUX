# ACRUX — Auditable Cloud-agnostic Runtime for Unified eXperiments

Plataforma interna de IA (IDP) declarativa, auditável e portável para orquestrar, avaliar e auditar fluxos heterogêneos — combinando **ML clássico**, **agentes/LLMs**, **arquiteturas artesanais em PyTorch** e **pipelines mistas** — sem refazer código entre ambientes locais (`macOS ARM64` / `WSL2 + CUDA`) e clusters Kubernetes.

## Visão Geral da Arquitetura

- **Storage & Integridade (`MinIO`):** buckets para datasets, artefatos (`ONNX`, `safetensors`), cache local (`.cache/classifier.onnx`, `artifact_manifest.json`) e auditoria (`acrux-audit`) com verificação SHA-256.
- **Metadados & Auditoria (`PostgreSQL`):** registro de eventos de inferência e linhagem via `trace_id`, latência, versão de modelo/prompt e arquitetura do nó.
- **Experiment Tracking & Avaliação (`MLflow`):** rastreamento de experimentos e métricas versionadas gravadas pelo avaliador desacoplado.
- **Evaluation-as-Code (`platform/evaluate.py`):** consome templates em `platform/eval_templates/` (`binary_classification_v1.py`, `reconstruction_v1.py`), aplica `overrides` do `platform.yaml` (como `threshold`) e carrega métricas customizadas (ex.: `projects/01-ml-classico/src/metrics.py`).
- **Gateway de Inferência (`platform/gateway.py`):** API em FastAPI com schemas Pydantic, propagação de `trace_id`, roteamento para o explainer e auditoria em MinIO + PostgreSQL.
- **Runner & Perfis (`platform/runner.py`):** lê `platform.yaml` e `infra/envs/` (`mac-arm64.yaml`, `wsl2-cuda.yaml`) para gerar manifestos de `batch/v1` `Job` com *hardening* (`runAsNonRoot`, `readOnlyRootFilesystem`, `allowPrivilegeEscalation: false`, `/tmp` em `emptyDir`) e suporte a `kubectl apply`.

## Estrutura do Repositório

```text
ACRUX-main/
├── ARCHITECTURE.md
├── README.md
├── requirements.txt
├── infra/
│   ├── envs/
│   │   ├── mac-arm64.yaml
│   │   └── wsl2-cuda.yaml
│   ├── kind/
│   │   └── cluster-3nodes.yaml
│   └── manifests/
│       ├── 01-minio.yaml
│       ├── 02-postgres.yaml
│       ├── 03-mlflow.yaml
│       └── 05-security-hardening.yaml
├── platform/
│   ├── audit_logger.py
│   ├── evaluate.py
│   ├── gateway.py
│   ├── runner.py
│   ├── storage.py
│   ├── tracking.py
│   ├── artifact_manifest.json
│   ├── requirements.txt
│   └── eval_templates/
│       ├── binary_classification_v1.py
│       └── reconstruction_v1.py
└── projects/
    ├── 01-ml-classico/
    ├── 02-llm-agent/
    ├── 03-pytorch-custom/
    └── 04-pipeline-mista/
```

## Setup Local (`.venv`) e Variáveis de Ambiente

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt -r platform/requirements.txt

export MINIO_ENDPOINT="http://localhost:9000"
export MINIO_ACCESS_KEY="acruxadmin"
export MINIO_SECRET_KEY="acruxsecret123"
export MLFLOW_TRACKING_URI="http://localhost:5000"
```

## Fluxos Principais

### 1. Avaliação Desacoplada (MLflow)

```bash
python platform/evaluate.py
```

### 2. Gateway de Inferência (FastAPI)

> **Nota sobre sombra do módulo `platform`:** o diretório `platform/` pode colidir com o módulo `platform` da biblioteca padrão do Python. Evite criar `platform/__init__.py` se isso causar conflito de importação e prefira iniciar via `--app-dir` ou `PYTHONPATH`.

```bash
export PYTHONPATH="$PWD"
python -m uvicorn --app-dir platform gateway:app --host 0.0.0.0 --port 8001
```

Teste rápido:

```bash
curl -s http://localhost:8001/health
curl -s -X POST http://localhost:8001/v1/pipelines/mixed/infer \
  -H "Content-Type: application/json" \
  -d '{"features":{"valor_transacao":4850,"media_historica":620,"novo_dispositivo":1},"threshold":0.3}'
```

### 3. Auditoria no Agente (`02-llm-agent`)

```bash
python projects/02-llm-agent/src/run.py
```

Grava o payload e metadados em `s3://acrux-audit/02-llm-agent/<trace_id>/agent_response.json` e na tabela de auditoria do PostgreSQL.

### 4. Geração e Validação de Jobs Kubernetes (`platform/runner.py`)

```bash
python platform/runner.py --project projects/04-pipeline-mista --env-profile mac-arm64
python platform/runner.py --project projects/04-pipeline-mista --env-profile wsl2-cuda
```

> **Atenção de mapeamento:** confira se `platform/runner.py` lê `nodeSelector` (camelCase), `resources.requests`/`resources.limits` (incluindo `nvidia.com/gpu`) e `llm_backend` conforme definido em `infra/envs/*.yaml` antes de rodar `--apply` em cluster.

## Limitações Conhecidas / Próximos Passos

- **Observabilidade LLM externa (LangFuse):** ainda não acoplada no MVP local (auditoria via MinIO + PostgreSQL).
- **Execução real em K8s:** validação local via `.venv` e *dry-run* de manifestos; aplicar em cluster com `kubectl apply` após revisar `nodeSelector` e `resources`.
- **Alinhamento do `runner.py`:** garantir o mapeamento exato das chaves de `infra/envs/*.yaml` (`nodeSelector`, `resources` aninhados e `llm_backend`).