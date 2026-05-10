# LLM Fine-tuning RLHF Lab

> End-to-end LLM fine-tuning laboratory — LoRA SFT → GRPO reward training → RLHF alignment loop, with MLflow + W&B experiment tracking, DeepEval quality metrics, and Dockerized FastAPI serving.

---

## Overview

TODO: Describe the problem — learning RLHF by doing it. This lab implements the full fine-tuning pipeline from supervised fine-tuning (SFT with LoRA/PEFT) through reward model training (GRPO) to policy alignment, tracks every experiment with MLflow and W&B, evaluates output quality improvement with DeepEval, and deploys the aligned model as a FastAPI service in Docker. Phase 2 scales training to GCP Vertex AI.

---

## Architecture

```
Base Model (DeepSeek-R1 / Qwen2.5)
    │
    ▼
┌────────────────────────────────────────────────┐
│         Phase 1: SFT (LoRA + PEFT)            │
│                                                │
│  Training Dataset (prompt-response pairs)      │
│         │                                      │
│  ┌──────▼──────────────────────────────────┐  │
│  │  TRL SFTTrainer + PEFT LoraConfig       │  │
│  │  (rank=16, alpha=32, target_modules)    │  │
│  └──────┬──────────────────────────────────┘  │
│         │ SFT Model Checkpoint                │
└─────────┼──────────────────────────────────────┘
          │
    ┌─────▼──────────────────────────────────────┐
    │         Phase 2: GRPO Reward Training      │
    │                                            │
    │  Preference Dataset (chosen vs. rejected)  │
    │         │                                  │
    │  ┌──────▼──────────────────────────────┐  │
    │  │  TRL GRPOTrainer + Reward Function  │  │
    │  └──────┬──────────────────────────────┘  │
    │         │ Reward Model Checkpoint          │
    └─────────┼──────────────────────────────────┘
              │
    ┌─────────▼──────────────────────────────────┐
    │        RLHF Alignment Loop                 │
    │                                            │
    │  SFT Policy ←── Reward Signal ←── GRPO    │
    │         │                                  │
    │         │ Aligned Model Checkpoint          │
    └─────────┼──────────────────────────────────┘
              │
    ┌─────────┴──────────────────────────────────┐
    │                                            │
    │  ┌───────────────┐  ┌───────────────────┐  │
    │  │  MLflow       │  │  W&B              │  │
    │  │  Experiment   │  │  Run Tracking     │  │
    │  │  Tracking     │  │  + GPU Metrics    │  │
    │  └───────────────┘  └───────────────────┘  │
    │                                            │
    │  ┌───────────────────────────────────────┐ │
    │  │  DeepEval: base vs SFT vs RLHF eval  │ │
    │  └───────────────────────────────────────┘ │
    └────────────────────────────────────────────┘
              │
    ┌─────────▼──────────────────────────────────┐
    │  FastAPI /generate endpoint (Docker)       │
    └─────────────────────────────────────────────┘
              │
    ┌─────────▼──────────────────────────────────┐
    │  Phase 2: GCP Vertex AI Training Job       │
    └─────────────────────────────────────────────┘
```

---

## Prerequisites

TODO: List versions after implementation.

- Python 3.11+
- CUDA-capable GPU (A100/H100 for full training; T4 for LoRA fine-tuning; CPU for smoke tests)
- Docker Desktop
- DeepSeek API key (eval judge)
- W&B account
- MLflow (local or remote)
- Langfuse account
- GCP project with Vertex AI API enabled (Phase 2)

---

## Setup

```bash
# TODO: fill in exact steps after scaffold
git clone <repo-url>
cd llm-finetuning-rlhf-lab
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
cp .env.example .env
# Edit .env with your API keys

# Run SFT smoke test (CPU, tiny model)
python scripts/run_sft.py --config configs/sft_config_smoke.yaml

# Run GRPO smoke test
python scripts/run_grpo.py --config configs/grpo_config_smoke.yaml
```

---

## Usage

```bash
# TODO: update after implementation

# Full SFT training
python scripts/run_sft.py --config configs/sft_config.yaml

# Full GRPO reward training
python scripts/run_grpo.py --config configs/grpo_config.yaml

# RLHF alignment loop
python scripts/run_rlhf.py --sft-checkpoint models/sft/ --reward-checkpoint models/reward/

# Evaluate fine-tuned models
python eval/deepeval_suite.py

# Generate eval report
python eval/report_builder.py

# Start serving endpoint
uvicorn src.api.main:app --reload
# or with Docker:
docker compose up

# View MLflow experiments
mlflow ui

# Run all tests
pytest tests/ -v
```

---

## Project Structure

```
llm-finetuning-rlhf-lab/
├── src/
│   ├── data/           # Dataset loading and preprocessing
│   ├── training/       # SFTTrainer, GRPOTrainer wrappers
│   ├── reward/         # Reward function implementations
│   ├── alignment/      # RLHF orchestration loop
│   └── api/            # FastAPI serving endpoint
├── configs/
│   ├── sft_config.yaml
│   ├── sft_config_smoke.yaml
│   ├── grpo_config.yaml
│   └── grpo_config_smoke.yaml
├── eval/
│   ├── deepeval_suite.py
│   ├── report_builder.py
│   └── results/
├── models/             # Saved checkpoints (gitignored)
├── data/
│   ├── sft_train.jsonl
│   └── preference_train.jsonl
├── docker/
│   ├── Dockerfile
│   └── docker-compose.yml
├── tests/
├── scripts/
│   ├── run_sft.py
│   ├── run_grpo.py
│   ├── run_rlhf.py
│   └── benchmark.py
├── docs/
├── .env.example
├── pyproject.toml
└── PROJECT_PLAN.md
```

---

## Key Concepts Learned

TODO: Fill in after completion.

- **LoRA / PEFT mechanics** — rank decomposition, which layers to target, rank vs. alpha trade-offs
- **SFTTrainer with TRL** — data collation, gradient checkpointing, bfloat16 training
- **GRPO algorithm** — group relative policy optimization vs. PPO — when to use which
- **Reward model design** — rule-based vs. trained reward functions, reward hacking risks
- **RLHF loop pitfalls** — KL penalty tuning, mode collapse, over-optimization
- **MLflow vs. W&B** — complementary tools: MLflow for artifact registry, W&B for real-time GPU charts
- **DeepEval for alignment evaluation** — measuring instruction-following improvement post-RLHF
- **bitsandbytes quantization** — 4-bit/8-bit QLoRA for fitting large models on consumer GPUs
- **Vertex AI custom training jobs** — packaging TRL training code as a container for GCP
