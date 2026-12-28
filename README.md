# ACRUX — Auditable Cloud-agnostic Runtime for Unified eXperiments

Plataforma Interna de IA (**IDP** — *Internal Developer Platform*) declarativa, auditável e portável para orquestrar **ML Clássico**, **LLMs/Agentes**, **Arquiteturas Artesanais (PyTorch)** e **Pipelines Mistas** sobre Kubernetes.

O nome **ACRUX** é uma referência à estrela mais brilhante do **Cruzeiro do Sul** (*Crux*), constelação símbolo do hemisfério sul e do Brasil.

---

## 🎯 Princípios de Design

- **Project-as-Code (GitOps):** cada projeto define seus estágios, recursos e avaliação em um `platform.yaml` declarativo.
- **Portabilidade Heterogênea:** o mesmo código roda sem alterações tanto em **Windows/WSL2 (`x86_64` + NVIDIA CUDA)** quanto em **macOS (`ARM64` Apple Silicon)** via perfis de ambiente (`infra/envs/`).
- **Auditoria & Linhagem Ponta a Ponta:** todo experimento e inferência gera `trace_id` único, `commit_hash` e verificação de integridade **SHA-256** registrados no **PostgreSQL** e **MLflow**.
- **Evaluation-as-Code:** templates de métricas desacoplados (`platform/eval_templates/`) executados fora do código de treino, com suporte a métricas customizadas versionadas.
- **Security by Design:** execução `non-root`, `readOnlyRootFilesystem`, namespaces isolados por projeto, `NetworkPolicies`, validação estrita com **Pydantic** e formatos seguros de artefatos (**ONNX** e **safetensors**, sem `pickle`).

---

## 🏗️ Arquitetura e Topologia

O cluster local **Kind** simula uma topologia distribuída com **3 nós virtuais**:

| Nó | Label | Responsabilidade |
|---|---|---|
| `control-plane` | `role=control` | MLflow, MinIO (S3), PostgreSQL, Gateway (`FastAPI`) e Runner |
| `worker-cpu` | `workload=cpu` | Pré-processamento, ML Clássico (`ONNX`) e avaliações |
| `worker-gpu` | `workload=gpu` | Treino PyTorch (`safetensors`) e inferência LLM (Ollama) |

```text
ACRUX/
├── docs/
│   └── ARCHITECTURE.md              # Guia técnico completo de arquitetura
├── infra/
│   ├── kind/
│   │   └── cluster-3nodes.yaml      # Definição dos 3 nós virtuais
│   ├── envs/
│   │   ├── mac-arm64.yaml           # Mapeamento de profiles para macOS ARM64
│   │   └── wsl2-cuda.yaml           # Mapeamento de profiles para WSL2 + CUDA
│   └── manifests/
│       └── 05-security-hardening.yaml # Namespaces isolados e NetworkPolicies
├── platform/
│   ├── gateway.py                   # API FastAPI + Pydantic + trace_id
│   ├── audit_logger.py              # Auditoria PostgreSQL + verificação SHA-256
│   ├── runner.py                    # Lê platform.yaml e gera/despacha K8s Jobs
│   ├── artifact_manifest.json       # Manifesto oficial de hashes SHA-256
│   └── eval_templates/
│       ├── binary_classification_v1.py
│       └── reconstruction_v1.py
└── projects/
    ├── 01-ml-classico/              # RandomForest -> ONNX + métrica customizada
    ├── 02-llm-agent/                # Ollama (llama3.2:3b) + prompt versionado
    ├── 03-pytorch-custom/           # Autoencoder PyTorch -> safetensors (GPU)
    └── 04-pipeline-mista/           # ONNX (CPU) -> roteamento -> LLM (GPU)
```

---

## 🚀 Projetos de Validação

| Projeto | Tipo | Formato Seguro | Template de Avaliação | Namespace K8s |
|---|---|---|---|---|
| `01-ml-classico` | Classificação Binária (CPU) | `ONNX` | `acrux/binary_classification_v1` | `acrux-01-ml-classico` |
| `02-llm-agent` | LLM Local / Agente (Ollama) | JSON Schema (Pydantic) | Structured Output + latência/tokens | `acrux-02-llm-agent` |
| `03-pytorch-custom` | Autoencoder Artesanal (GPU) | `safetensors` | `acrux/reconstruction_v1` | `acrux-03-pytorch-custom` |
| `04-pipeline-mista` | Classificador → LLM | `ONNX` + JSON Schema | Linhagem unificada via `trace_id` | `acrux-04-pipeline-mista` |

---

## 🛠️ Como Executar

### 1. Pré-requisitos
- Python 3.11+ (`.venv` ativado)
- Docker / Kind / `kubectl`
- **Ollama** com o modelo `llama3.2:3b` (para os projetos `02` e `04`)

### 2. Ativar o `port-forward` do PostgreSQL
```bash
kubectl port-forward -n acrux-system svc/postgres 5432:5432 > /dev/null 2>&1 &
```

### 3. Subir o Gateway FastAPI
```bash
uvicorn gateway:app --app-dir platform --host 0.0.0.0 --port 8081
```

Teste de inferência e auditoria:
```bash
curl -X POST http://localhost:8081/v1/infer \
  -H "Content-Type: application/json" \
  -d '{
    "project": "01-ml-classico",
    "step_name": "classifier",
    "model_version": "v0.1",
    "payload": {"valor": 1500.0, "novo_dispositivo": true}
  }'
```

### 4. Executar os Projetos

#### `01-ml-classico` (ONNX + Evaluation-as-Code)
```bash
python projects/01-ml-classico/src/train.py
python platform/eval_templates/binary_classification_v1.py \
  --predictions projects/01-ml-classico/outputs/predictions.json \
  --config projects/01-ml-classico/platform.yaml
python platform/runner.py projects/01-ml-classico/platform.yaml --dry-run
```

#### `03-pytorch-custom` (GPU + `safetensors`)
```bash
python projects/03-pytorch-custom/src/train.py
python platform/eval_templates/reconstruction_v1.py \
  --history projects/03-pytorch-custom/outputs/loss_history.json \
  --config projects/03-pytorch-custom/platform.yaml
python platform/runner.py projects/03-pytorch-custom/platform.yaml --dry-run
```

#### `02-llm-agent` (Ollama `llama3.2:3b`)
```bash
# Se o CLI ollama não estiver no PATH, baixe via API:
curl http://localhost:11434/api/pull -d '{"name": "llama3.2:3b"}'

python projects/02-llm-agent/src/run.py
```

#### `04-pipeline-mista` (SHA-256 + ONNX → LLM + `trace_id` único)
```bash
python projects/04-pipeline-mista/src/run_pipeline.py
```

### 5. Consultar Auditoria no PostgreSQL
```bash
kubectl exec -n acrux-system deploy/postgres -- \
  psql -U acrux -d acrux_db -c \
  "SELECT trace_id, project, step_name, model_version, prompt_version, latency_ms FROM inference_audit_log ORDER BY created_at DESC LIMIT 10;"
```

---

## 🔒 Hardening de Segurança (Fase 5)

Aplicar namespaces isolados e `NetworkPolicies`:
```bash
kubectl apply -f infra/manifests/05-security-hardening.yaml
kubectl get ns -l acrux.tier=project
kubectl get netpol -A
```

Todos os artefatos registrados em `platform/artifact_manifest.json` têm seu hash **SHA-256** verificado automaticamente antes do carregamento na inferência.

---

## ✅ Status do Roadmap

- [x] **Fase 1:** Fundação & Cluster Kind 3 nós (MinIO, PostgreSQL, MLflow)
- [x] **Fase 2:** Motor da Plataforma (`audit_logger.py`, `gateway.py`, `runner.py`)
- [x] **Fase 3:** `01-ml-classico` (`ONNX`), `03-pytorch-custom` (`safetensors`) e Evaluation-as-Code
- [x] **Fase 4:** `02-llm-agent` (Ollama real) e `04-pipeline-mista` com `trace_id` único
- [x] **Fase 5:** Hardening de Segurança (Namespaces isolados, `NetworkPolicies`, validação SHA-256)