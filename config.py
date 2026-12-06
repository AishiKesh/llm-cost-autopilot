from dataclasses import dataclass

@dataclass
class ModelConfig:
    provider: str            # 'groq' or 'gemini'
    model_id: str            # Provider model identifier
    input_cost_per_m: float   # Cost per million input tokens ($)
    output_cost_per_m: float  # Cost per million output tokens ($)
    avg_latency_sec: float    # Expected latency
    quality_tier: str         # 'high', 'medium', or 'low'

MODEL_REGISTRY = {
    # Tier 1: Simple tasks (Q&A, formatting, basic extraction)
    "tier1-cheap": ModelConfig(
        provider="groq",
        model_id="openai/gpt-oss-20b",
        input_cost_per_m=0.075,
        output_cost_per_m=0.30,
        avg_latency_sec=0.1,
        quality_tier="low"
    ),
    # Tier 2: Moderate tasks (Primary - Summarization, classification, structured analysis)
    "tier2-medium": ModelConfig(
        provider="gemini",
        model_id="gemini-3.8-flash",
        input_cost_per_m=0.75,
        output_cost_per_m=3.75,
        avg_latency_sec=0.4,
        quality_tier="medium"
    ),
    # Tier 2 Backup: Fallback model on Groq if Gemini returns a 503 high-demand error
    "tier2-backup": ModelConfig(
        provider="groq",
        model_id="qwen/qwen3.8-27b",
        input_cost_per_m=0.20,
        output_cost_per_m=0.40,
        avg_latency_sec=0.3,
        quality_tier="medium"
    ),
    # Tier 3: Complex tasks (Multi-step reasoning, coding, math derivations)
    "tier3-complex": ModelConfig(
        provider="groq",
        model_id="openai/gpt-oss-120b",
        input_cost_per_m=0.15,
        output_cost_per_m=0.60,
        avg_latency_sec=0.5,
        quality_tier="high"
    )
}