# Guia de Arquitetura e Especificações: ACRUX

**ACRUX** — *Auditable Cloud-agnostic Runtime for Unified eXperiments*

## 1. Visão e Objetivo

O **ACRUX** é uma **Plataforma Interna de IA (IDP – *Internal Developer Platform*)** declarativa, auditável e portável, capaz de gerenciar o ciclo de vida completo de **ML Clássico**, **LLMs/Agentes**, **Arquiteturas Artesanais (PyTorch)** e **Pipelines Mistas** (ex: saída de um classificador binário alimentando uma LLM).

**Requisito central de portabilidade:** O mesmo código de plataforma e dos projetos deve rodar sem alterações tanto em **macOS (Apple Silicon / ARM64)** quanto em **Windows + WSL2 (x86_64 + GPU NVIDIA RTX 5060 Ti 16 GB)**, simulando uma topologia multi-nó via Kubernetes local (`Kind` ou `k3d`).

## 2. Princípios de Design (O "Porquê" das Decisões)

| Princípio | Decisão Técnica | Por que isso importa | 
| ----- | ----- | ----- | 
| **Project-as-Code (GitOps)** | Cada projeto é um repositório/pasta padronizada (`pyproject.toml` + `platform.yaml`). | O Git vira a única fonte da verdade; elimina configuração manual em telas diferentes. | 
| **Separação de Preocupações** | Usuários escrevem **YAML de alto nível** (`profile: gpu`), nunca Terraform ou manifestos K8s. | Evita complexidade para pesquisadores, bloqueia erros de infraestrutura e reduz riscos de segurança/custo. | 
| **Portabilidade de Hardware** | Abstração via *profiles* de computação e *node labels* no Kubernetes + imagens Docker multi-arch (`amd64`/`arm64`). | Permite rodar o mesmo projeto em Mac (CPU/mock) ou WSL2 (CUDA/GPU) sem alterar uma linha de código. | 
| **Auditoria e Reprodutibilidade** | Hash `SHA-256` de datasets/artefatos + `trace_id` único + `Payload Logger` centralizado. | Garante rastreabilidade ponta a ponta exigida em ambientes regulados. | 
| **Evaluation-as-Code** | Templates de métricas versionados e executados *fora* do código do modelo. | Permite comparar experimentos de forma padronizada e recalcular novas métricas sem retreinar modelos. | 
| **Zero-Trust para Código** | Execução de treinos/métricas em *Jobs* efêmeros, não-root, filesystem *read-only* e `NetworkPolicies`. | Como a plataforma roda código arbitrário de usuários, o isolamento impede vazamento de segredos e movimento lateral. | 

## 3. Topologia e Portabilidade (Mac vs. Windows/WSL2)

Em qualquer máquina, o cluster local (`Kind`) é provisionado com **3 nós virtuais** para simular um ambiente distribuído real:

* **`control-plane`** (`role=control`): hospeda `MLflow`, `MinIO`, `PostgreSQL`, `Gateway` e o `ACRUX Runner`.

* **`worker-cpu`** (`workload=cpu`): executa pré-processamento, **ML Clássico** e avaliações leves.

* **`worker-gpu`** (`workload=gpu`): executa **PyTorch** e inferência de **LLMs**.

**Como a portabilidade funciona sem refazer código:**

1. **Perfis de Computação:** No `platform.yaml`, o usuário pede `profile: cpu-medium` ou `profile: gpu-single`. Um arquivo de configuração local do ambiente (`platform-env.yaml`, um para Mac e outro para WSL2) traduz esse perfil:

   * No **WSL2 (RTX 5060 Ti):** mapeia `gpu-single` para o nó `worker-gpu` com `nvidia.com/gpu: 1` e backend CUDA/vLLM/Ollama.

   * No **Mac (ARM64):** mapeia `gpu-single` para fallback em CPU (`worker-cpu`) ou endpoint externo (ex: Ollama rodando nativo no macOS via Metal).

2. **Imagens Multi-Arch:** Todas as imagens base são construídas compatíveis com `linux/amd64` e `linux/arm64` (usando `docker buildx`).

3. **Dependências Reprodutíveis:** Uso de `uv` ou `Poetry` (`pyproject.toml` + lockfile) dentro de cada projeto para isolar bibliotecas.

## 4. Componentes Modulares da Plataforma

| Módulo | Tecnologia no MVP | Responsabilidade | 
| ----- | ----- | ----- | 
| **1. Storage & Artifacts** | **MinIO** (S3-compatível) | Armazenar datasets versionados, artefatos de modelos (`ONNX`, `safetensors`), outputs de inferência e templates. | 
| **2. Metadados & Auditoria** | **PostgreSQL** | Guardar tabela de auditoria de inferências (`trace_id`, `input_payload`, `output_payload`, `model_version`, `latency`) e o *Metric Registry*. | 
| **3. Experiment Tracking** | **MLflow** | Registrar parâmetros, métricas agregadas, linhagem (`SHA-256` do dataset, `commit_hash`, `lockfile`) e versões de modelos. | 
| **4. LLM Serving & Tracing** | **Ollama** (ou vLLM no WSL2) + **LangFuse** (ou logger próprio) | Servir modelos locais e rastrear prompts, tokens, latência e respostas estruturadas. | 
| **5. Orquestrador / Runner** | **Python CLI/API (`acrux` / `runner.py`)** + **Kubernetes Jobs** (e opcionalmente Ray) | Ler o `platform.yaml`, validar contratos, despachar *Jobs* para o nó correto e rodar a avaliação desacoplada. | 
| **6. Gateway de Inferência** | **FastAPI** (`gateway.py`) | Ponto único de entrada para inferências; valida contratos (**Pydantic**), injeta `trace_id`, grava inputs no `audit_logger` e roteia entre CPU e GPU. | 

## 5. Os 4 Projetos de Validação (Testando toda a Plataforma)

Cada projeto vive dentro de `projects/` simulando um repositório independente de usuário:

1. **`01-ml-classico/` (XGBoost / Scikit-Learn)**

   * *Objetivo:* Validar execução em `worker-cpu`, schema tabular, serialização segura (`ONNX`) e métricas clássicas (`AUC`, `F1`, `Precision`, `Recall`).

2. **`02-llm-agent/` (LLM Local + Prompts Versionados)**

   * *Objetivo:* Validar `worker-gpu`, versionamento de *templates de prompt*, *structured output* (JSON Schema) e medição de latência/tokens.

3. **`03-pytorch-custom/` (Arquitetura Artesanal – ex: Autoencoder)**

   * *Objetivo:* Provar que a plataforma suporta código 100% customizado, dependências próprias no `pyproject.toml`, checkpoints por época e logs de *loss* em tempo real.

4. **`04-pipeline-mista/` (Classificador Binário → LLM)**

   * *Objetivo:* Validar a integração ponta a ponta: entrada tabular → `worker-cpu` gera score → ponte lógica (roteamento condicional) → `worker-gpu` gera explicação em linguagem natural → `trace_id` único unificando ambos os registros.

## 6. Especificação dos Contratos (`platform.yaml`)

Todo projeto segue a mesma estrutura declarativa e pode ser executado via `acrux run platform.yaml`:

```yaml
project: 04-pipeline-mista
version: 1.0.0

inputs:
  dataset: s3://datasets/fraude/v1.0/sample.parquet
  sha256_verify: true

stages:
  - name: classifier
    entrypoint: src/classifier/train.py
    compute:
      profile: cpu-medium
    tracking: mlflow
    artifact_format: onnx

  - name: explainer
    entrypoint: src/llm_explainer/run.py
    depends_on: [classifier]
    compute:
      profile: gpu-single
    model: llama3.2:3b
    tracking: langfuse

evaluation:
  template: acrux/binary_classification_v1
  overrides:
    threshold: 0.75
    custom_metrics:
      - name: custo_falso_negativo
        entrypoint: src/metrics.py:calc_business_cost
```

## 7. Auditoria, Reprodutibilidade e Templates de Métricas

### A. Auditoria de Experimentos (Treino)

Antes de iniciar qualquer treino, o `runner.py` (CLI `acrux`) registra automaticamente no MLflow/Postgres:

* `dataset_uri` + **`sha256`** do conteúdo do arquivo;

* `git_commit_hash` e `platform.yaml` utilizado;

* `lockfile_hash` (`uv.lock` / `poetry.lock`).

### B. Auditoria de Inferências (Consumo)

Toda chamada passa pelo `gateway.py`, que intercepta e salva no PostgreSQL/MinIO:

* `trace_id` (UUID único propagado entre etapas na pipeline mista);

* `model_version` e `prompt_version`;

* `input_payload` e `output_payload` (com opção de mascaramento de PII antes da gravação);

* `metadata` (timestamp, latência, nó/arquitetura que executou).

### C. Evaluation-as-Code (Métricas Desacopladas)

* O modelo **não** chama `mlflow.log_metric()` livremente; ele salva suas predições no MinIO.

* Um *Job* separado (o **Avaliador**) lê as predições, carrega o template padrão (ex: `acrux/binary_classification_v1`) + métricas customizadas do usuário e registra o resultado versionado (`metric_name:v1`).

## 8. Controles de Segurança Embutidos (MVP)

1. **Isolamento de Execução:** Containers dos *workers* rodam como usuário não-root (`runAsNonRoot: true`), filesystem *read-only* (exceto `/tmp`) e limites estritos de CPU/RAM.

2. **Isolamento de Rede e Acesso:** Um `Namespace` por projeto no Kubernetes + `NetworkPolicies` restringindo comunicação apenas ao `Gateway`, `MinIO` e `MLflow`.

3. **Proteção contra Prompt Injection e Quebra de Schema:** Validação estrita com **Pydantic** na entrada e saída de cada etapa (principalmente entre o classificador e a LLM).

4. **Formatos Seguros de Artefatos:** Proibir `pickle` (`.pkl`) na inferência; priorizar **`ONNX`** (ML clássico) e **`safetensors`** (PyTorch/LLMs), sempre validando o `SHA-256` antes do carregamento.

5. **Segredos:** Nenhuma chave ou senha no Git ou `platform.yaml`; injeção apenas via `Kubernetes Secrets` com escopo mínimo por projeto.

## 9. Estrutura de Diretórios do Repositório

```text
acrux/
├── docs/
│   └── ARCHITECTURE.md          # Este documento guia
├── infra/
│   ├── kind/
│   │   └── cluster-3nodes.yaml  # Definição dos 3 nós (control, worker-cpu, worker-gpu)
│   ├── envs/
│   │   ├── mac-arm64.yaml       # Tradução de profiles para macOS (fallback CPU/Metal)
│   │   └── wsl2-cuda.yaml       # Tradução de profiles para WSL2 (RTX 5060 Ti / CUDA)
│   └── manifests/               # Manifestos K8s (MinIO, Postgres, MLflow, NetworkPolicies)
├── platform/
│   ├── runner.py                # CLI `acrux`: lê platform.yaml e dispara K8s Jobs
│   ├── gateway.py               # FastAPI central + roteamento + trace_id
│   ├── audit_logger.py          # Grava inputs/outputs + SHA-256 no Postgres/MinIO
│   └── eval_templates/          # Suítes padrão de métricas (binary_clf_v1, llm_v1)
└── projects/
    ├── 01-ml-classico/
    ├── 02-llm-agent/
    ├── 03-pytorch-custom/
    └── 04-pipeline-mista/
```

## 10. Roadmap de Implementação

1. **Fase 1 – Fundação & Cluster Local:** Configurar o `Kind` (3 nós), os arquivos `mac-arm64.yaml` e `wsl2-cuda.yaml`, e subir `MinIO`, `PostgreSQL` e `MLflow`.

2. **Fase 2 – Motor da Plataforma:** Implementar `audit_logger.py` (SHA-256 + `trace_id`), `gateway.py` (FastAPI + Pydantic) e `runner.py` (CLI `acrux`) lendo o `platform.yaml`.

3. **Fase 3 – Projetos 01 e 03:** Subir `01-ml-classico` (ONNX) e `03-pytorch-custom` (safetensors) com os *templates de métricas* desacoplados.

4. **Fase 4 – Projetos 02 e 04:** Integrar `Ollama` (GPU no WSL2 / fallback no Mac), criar o `02-llm-agent` e conectar a `04-pipeline-mista` ponta a ponta.

5. **Fase 5 – Hardening de Segurança:** Ativar `Namespaces` por projeto, `NetworkPolicies`, execução `non-root` e verificação automática de `SHA-256` antes do carregamento de modelos.