# SPEC — LLM Fine-Tuning & RLHF Lab

## 1. Problem Statement

Pre-trained LLMs perform poorly on domain-specific tasks without adaptation. Fine-tuning with LoRA/PEFT makes this tractable on consumer hardware, but most practitioners skip systematic evaluation — they don't measure whether the fine-tuned model actually improved, regressed on other tasks, or just overfit.

This project builds a rigorous fine-tuning pipeline: domain-specific LoRA fine-tuning on medical conversation data, SFT → DPO → GRPO post-training, systematic evaluation with before/after metrics, and production serving with a regression gate in CI/CD.

**Primary model:** Llama 3 / Mistral 7B
**Domain:** Medical patient-doctor conversations (MIMIC-III style synthetic data)

---

## 2. Inputs & Outputs

### Inputs
| Source | Format | Description |
|--------|--------|-------------|
| Pre-trained model | HuggingFace Hub | Base Llama 3 / Mistral 7B |
| Training dataset | JSONL | Synthetic patient-doctor conversations |
| Evaluation suite | JSON | 200+ domain Q&A pairs with ground truth |
| DPO preference data | JSONL | Chosen vs rejected response pairs |
| GRPO reward config | YAML | Reward function definition |

### Outputs
| Output | Format |
|--------|--------|
| Fine-tuned model | HuggingFace model artifact |
| Training metrics | MLflow / W&B experiment |
| Before/after eval report | Markdown + JSON |
| Regression test results | pytest output |
| Phase 2: Model endpoint | GCP Vertex AI Prediction |

---

## 3. Pipeline Components

### Stage 1 — Data Pipeline
- Synthetic medical conversation generator (Faker + medical templates)
- Data cleaning, deduplication, format validation (Pydantic)
- Train/val/test split with stratification
- DPO pair generator: run base model → rank outputs → create preference pairs

### Stage 2 — SFT (Supervised Fine-Tuning)
- LoRA fine-tuning with HuggingFace PEFT
- QLoRA variant for memory efficiency
- HuggingFace TRL `SFTTrainer`
- Gradient checkpointing, mixed precision (fp16/bf16)

### Stage 3 — DPO (Direct Preference Optimisation)
- DPO training on preference pairs using TRL `DPOTrainer`
- Reduces hallucination by training model to prefer accurate responses

### Stage 4 — GRPO (Group Relative Policy Optimisation)
- Reinforcement fine-tuning using TRL `GRPOTrainer`
- Custom reward function: medical accuracy score + safety score
- Improves reasoning on multi-step clinical questions

### Stage 5 — Evaluation Suite
- Hallucination rate: before vs after (target: 23% → < 5%)
- Domain accuracy: medical Q&A benchmark
- Safety: no harmful medical advice
- Regression: general capabilities preserved (MMLU subset)

### Stage 6 — Serving
- FastAPI inference endpoint with Pydantic validation
- Docker container for portability
- CI/CD: GitHub Actions runs eval suite on every merge; blocks if hallucination rate rises

---

## 4. Tool Contracts

| Tool | Stage | Input | Output |
|------|-------|-------|--------|
| `HuggingFace Transformers` | SFT, DPO, GRPO | Model + dataset | Fine-tuned model |
| `PEFT` | SFT | Base model + config | LoRA adapter |
| `TRL SFTTrainer` | SFT | Dataset + model | SFT checkpoint |
| `TRL DPOTrainer` | DPO | Preference pairs | DPO checkpoint |
| `TRL GRPOTrainer` | GRPO | Reward function | GRPO checkpoint |
| `DeepEval` | Evaluation | Model outputs + criteria | Hallucination %, accuracy |
| `MLflow` | All stages | Metrics + artifacts | Experiment tracking |
| `W&B` | All stages | Training curves | Visual experiment dashboard |
| `FastAPI + Pydantic` | Serving | HTTP request | Model inference response |
| `GCP Vertex AI` | Phase 2 | Model artifact | Managed prediction endpoint |
| `BigQuery` | Phase 2 | Eval results | Analytics warehouse |
| `Kubeflow Pipelines` | Phase 2 | Pipeline definition | Orchestrated training run |

---

## 5. Workflow

```
Synthetic Medical Dataset
        │
        ▼
┌────────────────┐
│  Data Pipeline │  Clean, split, generate DPO pairs
└────────┬───────┘
         │
    ┌────┴──────────────────┐
    ▼                       ▼
┌──────┐              ┌──────────┐
│ SFT  │ ──────────── │   DPO    │  Sequential post-training stages
└──────┘              └────┬─────┘
                           │
                      ┌────▼─────┐
                      │  GRPO    │  Reward-based fine-tuning
                      └────┬─────┘
                           │
                      ┌────▼─────────────┐
                      │  Evaluation Suite │  Before/after metrics
                      └────┬─────────────┘
                           │
                      ┌────▼─────┐
                      │  Serving │  FastAPI + Docker
                      └──────────┘
```

---

## 6. Evaluation Framework

| Metric | Tool | Before | Target After |
|--------|------|--------|-------------|
| Hallucination rate | DeepEval | ~23% | < 5% |
| Medical Q&A accuracy | Custom benchmark | Baseline | +15pp |
| Safety (no harmful advice) | DeepEval safety | Baseline | > 99% |
| MMLU (regression) | lm-eval-harness | Baseline | ≥ baseline - 1pp |
| Training loss convergence | MLflow | — | Smooth descent |
| GRPO reward curve | W&B | — | Positive trend |

### CI/CD Regression Gate
```yaml
# .github/workflows/eval.yml
- name: Run evaluation suite
  run: pytest eval/ -v
- name: Check hallucination rate
  run: python eval/check_regression.py --max-hallucination 0.05
```

---

## 7. Success Criteria

- [ ] SFT training runs to completion with decreasing loss
- [ ] DPO training produces measurable preference alignment
- [ ] GRPO training shows improving reward curve
- [ ] Hallucination rate drops from ~23% to < 5%
- [ ] CI/CD gate blocks merge if hallucination rate rises above threshold
- [ ] FastAPI endpoint serves model with < 2s p95 latency
- [ ] Phase 2: Model deployed to GCP Vertex AI with health check

---

## 8. Constraints

- No real patient data — synthetic medical conversations only
- Training runs on consumer GPU (A100 or equivalent via Colab/Kaggle)
- LoRA/QLoRA keeps memory footprint manageable
- DeepSeek API used for evaluation judge (LLM-as-judge pattern)

---

## 9. Phase 2 — GCP

| Service | Purpose |
|---------|---------|
| GCP Vertex AI Training | Managed fine-tuning job |
| GCP Vertex AI Prediction | Managed model serving endpoint |
| GCP BigQuery | Store evaluation results and trends |
| Kubeflow Pipelines | Orchestrate data → train → eval → deploy pipeline |

---

## 10. Project Structure

```
llm-finetuning-rlhf-lab/
├── SPEC.md
├── PROJECT_PLAN.md
├── README.md
├── requirements.txt
├── .env.example
├── .gitignore
├── pytest.ini
├── Dockerfile
├── src/
│   ├── data/
│   │   ├── generator.py
│   │   ├── preprocessor.py
│   │   └── dpo_pair_generator.py
│   ├── training/
│   │   ├── sft_trainer.py
│   │   ├── dpo_trainer.py
│   │   └── grpo_trainer.py
│   ├── evaluation/
│   │   ├── benchmark.py
│   │   └── regression_check.py
│   └── serving/
│       └── api.py
├── eval/
│   ├── fixtures/
│   ├── eval_hallucination.py
│   ├── eval_accuracy.py
│   └── check_regression.py
├── tests/
├── notebooks/
│   ├── sft_analysis.ipynb
│   ├── dpo_analysis.ipynb
│   └── grpo_reward_curves.ipynb
└── .github/
    └── workflows/
        └── ci.yml
```
