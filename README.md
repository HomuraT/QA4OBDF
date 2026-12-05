# QA4OBDF: Evaluation & Baselines

Official evaluation harness and baseline implementations for **QA4OBDF: A Benchmark for Question Answering over Ontology-Based Data Federation** (AAAI 2027).

- **Dataset (Hugging Face)**: [huggingface.co/datasets/HMTT/QA4OBDF](https://huggingface.co/datasets/HMTT/QA4OBDF)

## Overview

This repository provides execution-based evaluation over Virtual Knowledge Graphs (VKGs) and DuckDB databases, together with the nine baseline methods evaluated in the paper:

| Paradigm | Methods | Entry Point |
|---|---|---|
| **Text-to-SQL** | `schema_only`, `schema_only_cot`, `dail_sql`, `react_original` | `baselines.text2sql.runner` |
| **Text-to-SPARQL** | `DFSL` | `baselines.text2sparql.runner` |
| **Text-to-SPARQL** | `SPARQL-LLM` | `baselines.text2sparql.sparql_llm_orchestrate` |
| **VKG-based** | `ontology` (Ontology-only), `mapping_all` (Mapping-augmented), `mapping_rag` (Mapping-RAG) | `baselines.text2sparql.mapping_aware.run` |

All methods are evaluated strictly with execution-based metrics against gold query results:
- **Exact Match (EM)**: exact result-set match (`execution_match`).
- **Soft Table Similarity (STS)**: column-order/name-invariant partial credit (`table_similarity_score`).

## Setup

### 1. Install Python dependencies

Requires Python >= 3.12 and [uv](https://docs.astral.sh/uv/):

```bash
uv sync
```

### 2. Download the QA4OBDF dataset

Download the benchmark splits and VKG archive from Hugging Face into `datasets/`:

```bash
uvx --from huggingface_hub hf download HMTT/QA4OBDF --repo-type dataset --local-dir datasets
tar -xzf datasets/vkgs.tar.gz -C datasets
```

After extraction, `datasets/` contains `datasets/benchmarks/{main,subset500,subset30}/` and `datasets/vkgs/`.

### 3. Configure model endpoints

```bash
cp src/config/api_and_models.py.sample src/config/api_and_models.py
```

Edit `src/config/api_and_models.py` with your OpenAI-compatible `api_key`, `base_url`, and model names.

### 4. Install Ontop CLI (required for SPARQL / VKG-based methods)

Download Ontop CLI (e.g., `ontop-cli-5.5.0.zip` from [Ontop Releases](https://github.com/ontop/ontop/releases)) and install it with Java 17+:

```bash
ONTOP_ZIP=/path/to/ontop-cli-5.5.0.zip bash scripts/setup_ontop.sh
source .env.ontop
```

## Running Baselines

### Text-to-SQL (`schema_only`, `schema_only_cot`, `dail_sql`, `react_original`)

```bash
uv run -m baselines.text2sql.runner \
  --input datasets/benchmarks/subset500/federated.jsonl \
  --databases datasets/benchmarks/subset500/databases.json \
  --dataset-ready-root datasets/vkgs \
  --method dail_sql \
  --model-config local_qwen_3_8b \
  --concurrency 4 \
  --output outputs/text2sql/subset500/qwen3_8b/federated/dail_sql
```

*(For `dail_sql`, pass `--example-pool <path>` pointing to an external non-evaluation example pool and `--embedding-model-config local_qwen_3_embedding_8b`.)*

### Text-to-SPARQL — DFSL

```bash
uv run -m baselines.text2sparql.runner \
  --input datasets/benchmarks/subset500/federated.jsonl \
  --databases datasets/benchmarks/subset500/databases.json \
  --dataset-ready-root datasets/vkgs \
  --model-config local_qwen_3_8b \
  --embedding-model-config local_qwen_3_embedding_8b \
  --example-pool baselines/text2sparql/fewshot_sources/manual_format/manual_format_examples.jsonl \
  --top-k 3 \
  --output outputs/text2sparql/subset500/qwen3_8b/federated/dfsl
```

### Text-to-SPARQL — SPARQL-LLM

`SPARQL-LLM` runs its retrieval/validation loop in an isolated virtual environment (`baselines/text2sparql/methods/sparql_llm_lock.txt`):

```bash
uv venv .venv-sparql-llm --python 3.12
uv pip install --python .venv-sparql-llm/bin/python -r baselines/text2sparql/methods/sparql_llm_lock.txt

uv run -m baselines.text2sparql.sparql_llm_orchestrate \
  --input datasets/benchmarks/subset500/federated.jsonl \
  --databases datasets/benchmarks/subset500/databases.json \
  --dataset-ready-root datasets/vkgs \
  --model-config local_qwen_3_8b \
  --embedding-model-config local_qwen_3_embedding_8b \
  --sparql-llm-python .venv-sparql-llm/bin/python \
  --output outputs/text2sparql/subset500/qwen3_8b/federated/sparql_llm
```

### VKG-based (`ontology`, `mapping_all`, `mapping_rag`)

```bash
uv run -m baselines.text2sparql.mapping_aware.run \
  --inputs datasets/benchmarks/subset500/federated.jsonl datasets/benchmarks/subset500/non_federated.jsonl \
  --databases datasets/benchmarks/subset500/databases.json \
  --dataset-ready-root datasets/vkgs \
  --model-config local_qwen_3_8b \
  --embed-config local_qwen_3_embedding_8b \
  --arms ontology,mapping_all,mapping_rag \
  --out outputs/vkg_based/subset500/qwen3_8b
```

## Repository Structure

```text
.
├── pyproject.toml
├── configs/vkg_import.py             # Ontop CLI resolution
├── scripts/setup_ontop.sh            # Ontop CLI installation helper
├── src/
│   ├── config/api_and_models.py.sample
│   ├── database/                     # DuckDB / SQLite session utilities
│   ├── evaluation/                   # Execution evaluator (EM & STS), SQL/SPARQL runners
│   └── ontop/                        # Ontop endpoint lifecycle & OBDA compatibility
├── baselines/
│   ├── common/                       # Shared model client, IO, logging, SPARQL tool
│   ├── text2sql/                     # Schema-only, CoT, DAIL-SQL, ReAct runners & adapters
│   └── text2sparql/                  # DFSL, SPARQL-LLM, and mapping_aware (VKG-based) runners
└── tests/                            # Unit tests for evaluation and baseline modules
```

## Tests

```bash
uv run pytest -q
```

## Citation

```bibtex
@inproceedings{ren2027qa4obdf,
  title     = {{QA4OBDF}: A Benchmark for Question Answering over Ontology-Based Data Federation},
  author    = {Ren, Lin and Xiao, Guohui and Yue, Zhiyan and Gu, Zhenzhen and Calvanese, Diego},
  booktitle = {Proceedings of the 41st AAAI Conference on Artificial Intelligence (AAAI)},
  year      = {2027}
}
```
