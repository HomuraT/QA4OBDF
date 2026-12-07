<div align="center">

# QA4OBDF: A Benchmark for Question Answering over Ontology-Based Data Federation

**AAAI 2027**

Lin Ren<sup>1,2</sup>, Guohui Xiao<sup>1,2*</sup>, Zhiyan Yue<sup>1,2</sup>, Zhenzhen Gu<sup>3</sup>, Diego Calvanese<sup>4</sup>

<sup>1</sup>Southeast University &nbsp;·&nbsp; <sup>2</sup>Key Lab of New Generation AI Tech & Its Interdisciplinary Applications (MOE) &nbsp;·&nbsp; <sup>3</sup>Nanchang University &nbsp;·&nbsp; <sup>4</sup>Free University of Bozen-Bolzano

[![AAAI 2027](https://img.shields.io/badge/AAAI-2027-b31b1b.svg)](#citation)
[![Technical Appendix](https://img.shields.io/badge/Technical%20Appendix-PDF-blue.svg)](TechnicalAppendix.pdf)
[![Dataset on Hugging Face](https://img.shields.io/badge/%F0%9F%A4%97%20Dataset-HMTT%2FQA4OBDF-ffd21e.svg)](https://huggingface.co/datasets/HMTT/QA4OBDF)
[![Python 3.12+](https://img.shields.io/badge/Python-3.12%2B-3776ab.svg)](pyproject.toml)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

</div>

---

## Overview

**QA4OBDF** is a benchmark for natural language question answering over **Ontology-Based Data Federation (OBDF)**, where multiple heterogeneous relational databases are integrated under a single domain ontology via declarative Virtual Knowledge Graph (VKG) mappings.

This repository hosts the official **execution-based evaluation harness**, **nine baseline implementations** (Text-to-SQL, Text-to-SPARQL, and VKG-based methods), and the **[Technical Appendix (Appendices A–G)](TechnicalAppendix.pdf)**. The complete benchmark dataset (73 VKGs, 4,808 questions with paired executable SQL & SPARQL queries) is hosted on Hugging Face at **[huggingface.co/datasets/HMTT/QA4OBDF](https://huggingface.co/datasets/HMTT/QA4OBDF)**.

<div align="center">
  <img src="assets/teaser.png" alt="QA4OBDF federated question example" width="600" />
  <br />
  <em>Figure 1: A federated question over two relational databases requiring entity deduplication, value normalization, and cross-source join.</em>
</div>

---

## Benchmark Construction & Statistics

QA4OBDF is constructed through a five-stage pipeline combining LLM-assisted drafting, automated execution validation, and human expert review, yielding **73 VKGs** (**33 federated** + **40 single-source**) and **4,808 questions** (**1,006 federated** + **3,802 single-source**).

<div align="center">
  <img src="assets/construction_framework.png" alt="QA4OBDF five-stage construction pipeline" width="100%" />
  <br />
  <em>Figure 2: Five-stage construction pipeline of QA4OBDF.</em>
</div>

<br />

| Split | Federated | Single-Source | Total | VKGs | Usage |
|---|---:|---:|---:|---:|---|
| **QA4OBDF (Main)** | 1,006 | 3,802 | **4,808** | 73 | Full benchmark release |
| **QA4OBDF-500** | 250 | 250 | **500** | 39 | Main evaluation split (Table 5 & 6) |
| **QA4OBDF-30** | 28 | 2 | **30** | 16 | Frontier LLM diagnostic probe (Table 7) |

<div align="center">
  <img src="assets/federated_domain_stats.png" alt="Federated domain and source database distribution" width="440" />
  <br />
  <em>Domain and cross-source integration capability distribution across the 33 federated VKGs (1,006 cross-source questions; 2–10 source DBs per VKG, avg. 4.1).</em>
</div>

---

## Main Experimental Results

All methods are evaluated strictly by **execution-based metrics** against gold query results: **Exact Match (EM)** and **Soft Table Similarity (STS)** in parentheses (both in percent). Bold marks the best result per column within each method family.

### Results on `QA4OBDF-500`

| Paradigm | Method | Single: Qwen3-8B | Single: Qwen3.5-9B | Single: Qwen3.6-27B | Single: Qwen3-32B | Fed: Qwen3-8B | Fed: Qwen3.5-9B | Fed: Qwen3.6-27B | Fed: Qwen3-32B |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| *Text-to-SQL* | Schema-only | 33.6 (35.3) | 26.4 (30.8) | 43.6 (48.2) | 37.2 (39.0) | 5.2 (12.0) | 1.2 (6.6) | 4.4 (8.8) | 7.2 (17.4) |
| *Text-to-SQL* | Schema-only + CoT | 33.6 (37.8) | **32.8** (35.8) | 44.8 (48.6) | 39.6 (46.3) | 7.2 (14.4) | 2.8 (9.4) | 5.6 (14.9) | 8.4 (19.5) |
| *Text-to-SQL* | DAIL-SQL | 32.0 (38.9) | 27.2 (32.4) | 42.4 (46.1) | 39.2 (46.3) | 6.4 (13.0) | **3.6** (10.0) | 6.0 (11.7) | 10.0 (19.7) |
| *Text-to-SQL* | ReAct | **38.0** (45.4) | 31.2 (36.0) | **52.8** (56.8) | **46.4** (55.3) | **8.0** (16.7) | 3.6 (9.2) | **7.6** (14.7) | **10.4** (22.2) |
| *Text-to-SPARQL* | SPARQL-LLM | 2.4 (3.2) | 2.8 (3.6) | 8.0 (9.9) | 3.6 (4.0) | 6.0 (10.5) | 5.2 (11.1) | 12.0 (22.3) | 5.2 (12.0) |
| *Text-to-SPARQL* | DFSL | **7.6** (10.6) | **4.0** (5.2) | **19.2** (23.6) | **13.6** (18.9) | **7.2** (14.5) | **6.8** (11.9) | **12.0** (22.6) | **12.8** (25.1) |
| *VKG-based* | Ontology-only | 4.8 (6.2) | 4.4 (6.7) | 12.8 (16.9) | 7.6 (10.5) | 6.4 (11.6) | 8.4 (17.8) | 8.4 (19.7) | 10.4 (17.6) |
| *VKG-based* | Mapping-augmented | 9.2 (12.0) | **9.2** (14.2) | 22.0 (27.3) | **14.8** (22.0) | 7.6 (14.2) | 9.2 (18.6) | **12.8** (25.5) | **10.4** (20.9) |
| *VKG-based* | Mapping-RAG | **9.2** (13.0) | 9.2 (13.3) | **23.6** (29.6) | 14.8 (21.6) | **8.0** (15.0) | **9.2** (21.0) | 12.4 (26.8) | 9.2 (21.1) |

### Effect of Declarative Mappings Across Integration Capabilities

Providing declarative mappings alongside the ontology consistently improves accuracy, with the largest gains on **multi-hop (MH)** and **aggregation (AGG)** cross-source queries:

<div align="center">
  <img src="assets/capability_delta.png" alt="Gain of Mapping-augmented over Ontology-only on federated QA4OBDF-500" width="560" />
  <br />
  <em>Figure 3: Gain of Mapping-augmented over Ontology-only across the six integration capabilities on the federated split of QA4OBDF-500.</em>
</div>

### Frontier & Open-Weight Probe on `QA4OBDF-30`

| Group | Model | DAIL-SQL | Mapping-augmented SPARQL |
|---|---|---:|---:|
| *Frontier* | GPT-5.5 | 6.7 (13.4) | 13.3 (20.1) |
| *Frontier* | GPT-5.4 | 10.0 (16.4) | 23.3 (42.1) |
| *Frontier* | GPT-5.4-mini | 10.0 (12.4) | 10.0 (23.4) |
| *Frontier* | Claude-Opus-4.8 | 10.0 (24.9) | 16.7 (**42.9**) |
| *Frontier* | Claude-Sonnet-4.6 | 13.3 (**29.0**) | 13.3 (33.7) |
| *Frontier* | DeepSeek-V4-Pro | 13.3 (19.0) | 16.7 (37.0) |
| *Frontier* | DeepSeek-V4-Flash | 10.0 (20.7) | 6.7 (26.7) |
| *Frontier* | GLM-5.2 | 3.3 (9.8) | 16.7 (34.4) |
| *Small-scale* | Qwen3-32B | 16.7 (**22.8**) | 6.7 (15.6) |
| *Small-scale* | Qwen3.6-27B | 3.3 (7.5) | 6.7 (**19.7**) |
| *Small-scale* | Qwen3.5-9B | 6.7 (12.3) | 6.7 (15.2) |
| *Small-scale* | Qwen3-8B | 13.3 (20.2) | 0.0 (5.3) |

---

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

---

## Running Baselines

| Paradigm | Methods | Entry Point |
|---|---|---|
| **Text-to-SQL** | `schema_only`, `schema_only_cot`, `dail_sql`, `react_original` | `baselines.text2sql.runner` |
| **Text-to-SPARQL** | `DFSL` | `baselines.text2sparql.runner` |
| **Text-to-SPARQL** | `SPARQL-LLM` | `baselines.text2sparql.sparql_llm_orchestrate` |
| **VKG-based** | `ontology`, `mapping_all`, `mapping_rag` | `baselines.text2sparql.mapping_aware.run` |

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

---

## Repository Structure

```text
.
├── TechnicalAppendix.pdf             # Technical Appendix (Appendices A–G)
├── assets/                           # Figures displayed in README
├── pyproject.toml
├── configs/vkg_import.py             # Ontop CLI resolution
├── scripts/
│   ├── setup_ontop.sh                # Ontop CLI installation helper
│   └── text2sql/build_external_example_pool.py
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
