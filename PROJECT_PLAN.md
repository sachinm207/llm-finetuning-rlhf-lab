# LLM Fine-tuning RLHF Lab — Project Plan

| Field | Value |
|---|---|
| **Repo** | llm-finetuning-rlhf-lab |
| **Spec Reference** | llm-fine-tunning-projects.md → LLM Fine-tuning RLHF Lab |
| **LLM** | DeepSeek-R1 / Qwen2.5 (base), DeepSeek (eval judge) |
| **Approach** | HuggingFace TRL → PEFT LoRA SFT → GRPO reward training → DeepEval post-training eval → MLflow + W&B experiment tracking → FastAPI serving → Docker → Phase 2 GCP Vertex AI |

---

## Progress Tracker

| # | Task | Status |
|---|---|---|
| 1 | Scaffold repo, CI, pre-commit hooks, Docker base | pending |
| 2 | Install and pin all dependencies | pending |
| 3 | Prepare SFT training dataset (prompt-response pairs) | pending |
| 4 | Implement LoRA SFT with HuggingFace TRL + PEFT | pending |
| 5 | Implement GRPO reward model training | pending |
| 6 | Run RLHF alignment loop (reward model → policy update) | pending |
| 7 | Evaluate fine-tuned model with DeepEval metrics | pending |
| 8 | Track experiments with MLflow | pending |
| 9 | Track experiments with W&B | pending |
| 10 | Write unit tests for training pipeline components | pending |
| 11 | Write integration tests (training run on small dataset) | pending |
| 12 | Build FastAPI model serving endpoint | pending |
| 13 | Containerize with Docker | pending |
| 14 | Build eval/ reporting suite (JSON + HTML) | pending |
| 15 | Phase 2 — GCP Vertex AI training job deployment | pending |
| 16 | Langfuse observability for inference | pending |
| 17 | Performance benchmarking (training throughput, inference latency) | pending |
| 18 | Write CLAUDE.md + README final pass | pending |
| 19 | Final polish, linting, type checks, tag v0.1.0 | pending |

---

## Detailed Task Breakdown

### 1. Scaffold repo, CI, pre-commit hooks, Docker base
- 1.0 Read spec: llm-fine-tunning-projects.md → RLHF Lab section
- 1.1 Initialize pyproject.toml with project metadata
- 1.2 Configure ruff + mypy in pyproject.toml
- 1.3 Set up pre-commit config (.pre-commit-config.yaml)
- 1.4 Add GitHub Actions CI workflow (.github/workflows/ci.yml)
- 1.5 Create directory skeleton: src/, tests/, eval/, data/, configs/, docker/
- 1.6 Create base Dockerfile (CUDA 12.1 + Python 3.11)
- 1.7 Verify: pre-commit run --all-files passes, CI green, docker build succeeds

### 2. Install and pin all dependencies
- 2.0 Read spec: confirm tool versions for TRL, PEFT, transformers, bitsandbytes
- 2.1 Add core deps to pyproject.toml / requirements.txt
- 2.2 Pin versions in requirements-lock.txt
- 2.3 Verify: pip install -e . succeeds in fresh venv (CPU mode)

### 3. Prepare SFT training dataset
- 3.0 Read spec: dataset format and task domain
- 3.1 Load and preprocess dataset (HuggingFace datasets library)
- 3.2 Implement prompt formatting (instruction-following template)
- 3.3 Split into train/validation/test sets
- 3.4 Write unit tests: tests/test_dataset.py
- 3.5 Verify: pytest tests/test_dataset.py passes

### 4. Implement LoRA SFT with TRL + PEFT
- 4.0 Read spec: LoRA hyperparameters (rank, alpha, target modules)
- 4.1 Configure PEFT LoraConfig
- 4.2 Implement SFTTrainer with TRL
- 4.3 Add training config (configs/sft_config.yaml)
- 4.4 Run smoke test: 10 steps on CPU with tiny model
- 4.5 Write unit tests: tests/test_sft_trainer.py
- 4.6 Verify: pytest tests/test_sft_trainer.py passes

### 5. Implement GRPO reward model training
- 5.0 Read spec: GRPO algorithm and reward signal definition
- 5.1 Implement reward function (rule-based or trained)
- 5.2 Configure GRPOTrainer with TRL
- 5.3 Add training config (configs/grpo_config.yaml)
- 5.4 Run smoke test: 5 GRPO steps on tiny model
- 5.5 Write unit tests: tests/test_grpo_trainer.py
- 5.6 Verify: pytest tests/test_grpo_trainer.py passes

### 6. Run RLHF alignment loop
- 6.0 Read spec: alignment loop design (SFT → reward model → PPO/GRPO)
- 6.1 Implement orchestration script: scripts/run_rlhf.py
- 6.2 Connect SFT model as policy model
- 6.3 Connect reward model for scoring
- 6.4 Run alignment loop on small dataset
- 6.5 Save checkpoints to models/
- 6.6 Verify: alignment loop completes without error

### 7. Evaluate fine-tuned model with DeepEval
- 7.0 Read spec: eval metrics for fine-tuned model
- 7.1 Create eval/deepeval_suite.py
- 7.2 Implement AnswerRelevancyMetric
- 7.3 Implement FaithfulnessMetric (if RAG-augmented)
- 7.4 Implement GEval for task-specific quality
- 7.5 Compare base model vs. SFT model vs. RLHF model
- 7.6 Verify: eval runs and produces comparison JSON

### 8. Track experiments with MLflow
- 8.0 Configure MLflow tracking URI
- 8.1 Log SFT run: hyperparams, train/eval loss curves
- 8.2 Log GRPO run: reward curve, KL divergence
- 8.3 Log model artifacts to MLflow registry
- 8.4 Verify: mlflow ui shows all runs

### 9. Track experiments with W&B
- 9.0 Configure W&B project
- 9.1 Integrate W&B with TRL Trainer (report_to="wandb")
- 9.2 Log GPU utilization and memory usage
- 9.3 Create comparison charts: base vs. SFT vs. RLHF
- 9.4 Verify: W&B dashboard shows runs

### 10. Write unit tests for training pipeline components
- 10.0 Review coverage gaps
- 10.1 Add tests for dataset preprocessing edge cases
- 10.2 Add tests for reward function correctness
- 10.3 Add mock fixtures for model loading
- 10.4 Verify: pytest tests/ --cov=src passes with > 70% coverage

### 11. Write integration tests (training run on small dataset)
- 11.0 Design integration test: 10-step SFT + 5-step GRPO on tiny model
- 11.1 Create tests/test_training_integration.py
- 11.2 Verify: pytest tests/test_training_integration.py passes in < 5 min (CPU)

### 12. Build FastAPI model serving endpoint
- 12.0 Read spec: API contract (generate endpoint, streaming support)
- 12.1 Create src/api/main.py with FastAPI app
- 12.2 Implement POST /generate endpoint with vLLM or transformers pipeline
- 12.3 Implement GET /health endpoint
- 12.4 Write integration tests: tests/test_api.py
- 12.5 Verify: pytest tests/test_api.py passes, uvicorn starts

### 13. Containerize with Docker
- 13.0 Write production Dockerfile (multi-stage build)
- 13.1 Write docker-compose.yml (api + mlflow services)
- 13.2 Test docker build + docker compose up
- 13.3 Verify: API accessible at localhost:8000/health

### 14. Build eval/ reporting suite
- 14.0 Aggregate results from DeepEval + MLflow + W&B
- 14.1 Write eval/report_builder.py → combined JSON summary
- 14.2 Add HTML template with training curves and eval metrics
- 14.3 Verify: python eval/report_builder.py produces valid output

### 15. Phase 2 — GCP Vertex AI training job
- 15.0 Set up GCP project, enable Vertex AI API
- 15.1 Write Vertex AI custom training job spec
- 15.2 Package training code as Vertex AI container
- 15.3 Submit and monitor training job
- 15.4 Verify: job completes, model artifact saved to GCS

### 16. Langfuse observability for inference
- 16.0 Add Langfuse tracing to FastAPI generate endpoint
- 16.1 Log prompt, completion, and latency
- 16.2 Log token usage per request
- 16.3 Verify: traces visible in Langfuse dashboard

### 17. Performance benchmarking
- 17.0 Create scripts/benchmark.py
- 17.1 Measure training throughput (tokens/sec) for SFT and GRPO
- 17.2 Measure inference latency (TTFT, TPS)
- 17.3 Output benchmark_results.json
- 17.4 Verify: benchmark runs without errors

### 18. Write CLAUDE.md + README final pass
- 18.0 Update README with actual architecture, setup steps, eval results
- 18.1 Write CLAUDE.md with codebase orientation for AI agents
- 18.2 Verify: README renders correctly on GitHub

### 19. Final polish, linting, type checks
- 19.0 Run ruff check --fix src/ tests/ eval/
- 19.1 Run mypy src/
- 19.2 Run pytest --tb=short (all tests green)
- 19.3 Tag v0.1.0 release
- 19.4 Verify: CI pipeline green end-to-end
