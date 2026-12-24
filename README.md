# LLM Cost Autopilot

An intelligent, ML-powered LLM routing system that reduces inference costs by automatically analyzing prompt complexity and selecting the most cost-effective model without compromising response quality.

## Project Overview

Developers building LLM-powered applications often face a significant challenge: high API costs caused by routing every request to expensive, high-performance language models, even when simpler and cheaper models are capable of handling the task. This leads to unnecessary inference expenses and makes it difficult to maintain a balance between cost efficiency and response quality.

**LLM Cost Autopilot** addresses this problem through an intelligent LLM routing layer that analyzes the complexity of incoming prompts and automatically selects the cheapest capable model for each request. Using an ML-based complexity classifier, the system evaluates incoming requests in **under 15ms** and routes them across different model tiers before making an external LLM call.

The system also incorporates multi-provider failover, automated quality verification, and continuous classifier improvement to ensure reliable routing decisions. With a measured **94.56% reduction in inference costs** while maintaining a response quality score of **4.88/5.0 (97.6% quality parity)**, the project demonstrates how intelligent model selection can significantly reduce LLM operating expenses without compromising response quality.

## Core Architecture & Features

### 1. Pre-Inference ML-Based Complexity Routing
*Files: `feature_extractor.py`, `router.py`*

The system analyzes incoming prompts using structural features such as word count, code syntax, reasoning keywords, and multi-step constraints. An ML-based classifier assigns each request to one of three complexity tiers:

- **Tier 1 – Routine Tasks:** `openai/gpt-oss-20b`
- **Tier 2 – Moderate Tasks:** `gemini-3.8-flash`
- **Tier 3 – Complex Reasoning:** `openai/gpt-oss-120b`

Based on the predicted complexity, the router selects the appropriate model before making an external LLM call, avoiding unnecessary use of expensive models for simpler tasks.

### 2. Multi-Provider Failover & Dynamic Configuration

To improve reliability, the system incorporates an automatic fallback mechanism for handling upstream API failures and rate limits. If the selected model becomes unavailable or a request fails, the router redirects the request to a backup model, `qwen/qwen3.8-27b`.

It also provides a configurable routing endpoint:

- `PUT /v1/routing-config` – Dynamically updates tier-to-model mappings without requiring container restarts.

This allows developers to adjust model selection as pricing, availability, and application requirements change.

### 3. Closed-Loop Quality Verification & Continuous Learning
*Files: `verifier.py`, `worker.py`, `retrain_flywheel.py`*

Cost optimization should not come at the expense of response quality. To address this, the system implements a continuous quality verification mechanism through two approaches:

- **Synchronous Verification:** The `auto_escalate` mechanism evaluates generated responses and escalates requests to a more capable model whenever the selected model fails to meet the required quality threshold.
- **Asynchronous Verification:** A background worker independently evaluates Tier-1 and Tier-2 responses against Tier-3 reference outputs using an LLM-as-a-Judge approach.

Under-routed requests and verification failures are recorded and used as additional training examples. These examples feed into the retraining pipeline, which periodically updates `classifier.pkl` to improve future routing decisions.

This creates a feedback loop that allows the classifier to learn from previous routing failures and improve its predictions over time.

### 4. Logging, Cost Tracking & Live Dashboard
*Files: `api.py`, `dashboard.py`*

Every request is recorded with relevant information, including timestamps, prompt hashes, predicted complexity tiers, selected models, inference costs, latency, and quality verification results.

The system uses a persistent SQLite database (`router_audit.db`) to maintain structured audit logs.

A Streamlit-based dashboard provides visibility into system performance through:

- Model usage and routing distribution.
- Inference cost tracking.
- Estimated cost savings.
- Request latency and performance statistics.
- Quality verification results.
- Routing and escalation statistics.

These insights help developers understand how intelligent model selection affects overall LLM operating costs.

### 5. Containerized Deployment & API Architecture

The application is packaged using Docker Compose and consists of two primary services:

- `llm-router-api` – Handles incoming completion requests, complexity classification, and intelligent model routing.
- `llm-verification-worker` – Performs background response evaluation and quality verification.

The backend is built using FastAPI, while SQLite provides persistent storage for request logs and audit information.

### 6. Public Deployment – Read-Only Dashboard

The publicly deployed version of LLM Cost Autopilot is intentionally designed as a **read-only dashboard**. The interactive prompt submission console is not exposed publicly to prevent unrestricted API usage from consuming the available free-tier LLM quota.

Visitors can explore the dashboard and view the project's routing statistics, cost analytics, and performance metrics without triggering new LLM requests.

The underlying routing architecture, ML classifier, model selection, failover, quality verification, and logging mechanisms remain unchanged. The modification applies only to the publicly accessible interface and does not alter the core project functionality.

## Key Performance Highlights

| Metric | Result |
|---|---|
| ML Classification Latency | Under 15ms |
| Inference Cost Reduction | **94.56%** |
| Response Quality Score | **4.88/5.0** |
| Quality Parity | **97.6%** |

## Technology Stack

| Component | Technologies |
|---|---|
| Programming Language | Python 3.11+ |
| LLM Models | GPT-OSS, Gemini Flash, Qwen |
| Backend Framework | FastAPI |
| Machine Learning | Scikit-learn |
| Quality Evaluation | LLM-as-a-Judge |
| Database | SQLite |
| Dashboard | Streamlit |
| Containerization | Docker, Docker Compose |
| Logging | Structured JSON Logs |

## Project Highlights

- Intelligent pre-inference model selection using an ML-based complexity classifier.
- Cost-aware routing across multiple LLM model tiers.
- Automatic failover to backup models.
- Synchronous and asynchronous response quality verification.
- Continuous classifier improvement through a feedback-driven retraining pipeline.
- Persistent request-level audit logging and cost tracking.
- Interactive telemetry dashboard with a read-only public deployment.

---

**LLM Cost Autopilot** demonstrates how machine learning, intelligent routing, and automated quality verification can work together to make LLM-powered applications more cost-efficient, reliable, and scalable.
