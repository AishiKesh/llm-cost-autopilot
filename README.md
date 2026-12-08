# LLM Cost Autopilot

## Project Overview

Developers building LLM-powered applications often face a significant challenge: high API costs caused by routing every request to powerful, expensive language models, even when simpler models are capable of handling the task. This results in unnecessary inference expenses and makes it difficult to balance cost efficiency with response quality.

**LLM Cost Autopilot** addresses this problem through an intelligent LLM routing layer that analyzes the complexity of incoming prompts and automatically selects the most cost-effective model capable of handling each request. Using an ML-based complexity classifier, the system evaluates requests in **under 15ms** and routes them across different model tiers before making an external LLM call.

The system also incorporates multi-provider failover, automated quality verification, and continuous classifier improvement to ensure reliable routing decisions. With a reported **94.56% reduction in inference costs** while maintaining a quality score of **4.88/5.0 (97.6% quality parity)**, the project demonstrates how intelligent model selection can significantly reduce LLM operating expenses without compromising response quality.

## Core Architecture & Features

### 1. Pre-Inference ML-Based Complexity Routing
*Files: `feature_extractor.py`, `router.py`*

The system analyzes incoming prompts using structural features such as word count, code syntax, reasoning keywords, and multi-step constraints. An ML-based classifier assigns each request to one of three complexity tiers:

- **Tier 1 – Routine Tasks:** `openai/gpt-oss-20b`
- **Tier 2 – Moderate Tasks:** `gemini-3.8-flash`
- **Tier 3 – Complex Reasoning:** `openai/gpt-oss-120b`

Based on the predicted complexity, the router selects the appropriate model before making an external LLM call, avoiding unnecessary use of expensive models for simpler tasks.

### 2. Multi-Provider Failover & Dynamic Configuration

The system includes a fallback mechanism to handle upstream API failures and rate limits. If the selected model becomes unavailable or a request fails, the router automatically redirects it to a backup model, `qwen/qwen3.8-27b`, improving service reliability.

It also provides a configurable routing endpoint, `PUT /v1/routing-config`, allowing developers to modify tier-to-model mappings dynamically without restarting the Docker containers.

### 3. Closed-Loop Quality Verification & Continuous Learning
*Files: `verifier.py`, `worker.py`, `retrain_flywheel.py`*

To ensure that cost optimization does not compromise response quality, the system implements a continuous quality verification mechanism through two approaches:

- **Synchronous Verification:** The `auto_escalate` mechanism evaluates responses and escalates requests to a more capable model whenever the generated output does not meet the required quality threshold.
- **Asynchronous Verification:** A background worker independently evaluates Tier-1 and Tier-2 responses against Tier-3 reference outputs using an LLM-as-a-Judge approach.

Under-routed requests and verification failures are recorded and used as additional training examples. These examples feed into the retraining pipeline, which periodically updates `classifier.pkl` to improve future routing decisions.

### 4. Containerized Deployment & Live Monitoring
*Files: `api.py`, `dashboard.py`*

The entire application is packaged using Docker Compose and consists of two primary services:

- `llm-router-api` – Handles incoming completion requests and intelligent model routing.
- `llm-verification-worker` – Performs background response evaluation and quality verification.

The system uses a persistent SQLite database (`router_audit.db`) to maintain structured audit logs containing request details, routing decisions, model usage, latency, and cost information.

A Streamlit-based dashboard provides visibility into system performance through live telemetry, including model usage, inference costs, routing statistics, and estimated cost savings.

## Key Performance Highlights

- **Routing Latency:** Under 15ms for ML-based complexity classification.
- **Inference Cost Reduction:** 94.56%.
- **Response Quality:** 4.88/5.0.
- **Quality Parity:** 97.6%.

## Tech Stack

- **Language:** Python 3.11+
- **LLM Models:** GPT-OSS, Gemini Flash, Qwen
- **Backend API:** FastAPI
- **Machine Learning:** Scikit-learn
- **Quality Evaluation:** Custom LLM-as-a-Judge verification
- **Database:** SQLite
- **Dashboard:** Streamlit
- **Containerization:** Docker & Docker Compose
