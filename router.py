import json
import os
import joblib
import pandas as pd
from datetime import datetime
from feature_extractor import extract_prompt_features
from config import MODEL_REGISTRY
from interface import send_request
from verifier import detect_use_case, judge_quality, queue_async_verification, append_json_log
from logger import log_request, calculate_gpt4o_cost

clf = joblib.load("classifier.pkl")

ROUTING_CONFIG_FILE = "routing_config.json"
DEFAULT_TIER_TO_MODEL = {
    "1": "tier1-cheap",    # openai/gpt-oss-20b (Groq)
    "2": "tier2-medium",   # gemini-3.8-flash (Google)
    "3": "tier3-complex"   # openai/gpt-oss-120b (Groq)
}

FALLBACK_MAP = {
    "tier1-cheap": "tier2-backup",   # qwen/qwen3.8-27b (Groq)
    "tier2-medium": "tier2-backup",  # qwen/qwen3.8-27b (Groq)
    "tier3-complex": "tier2-backup"
}

ESCALATION_LOG_FILE = "escalation_logs.json"


def get_tier_mapping() -> dict[int, str]:
    """Loads live tier-to-model mapping from disk, falling back to defaults for any missing tiers."""
    mapping = {int(k): v for k, v in DEFAULT_TIER_TO_MODEL.items()}
    if os.path.exists(ROUTING_CONFIG_FILE):
        try:
            with open(ROUTING_CONFIG_FILE, "r", encoding="utf-8") as f:
                raw = json.load(f)
                if isinstance(raw, dict):
                    for k, v in raw.items():
                        tier_num = int(str(k).replace("tier_", ""))
                        if tier_num in (1, 2, 3) and v in MODEL_REGISTRY:
                            mapping[tier_num] = v
        except (json.JSONDecodeError, ValueError):
            pass
    return mapping


def update_tier_mapping(new_mapping: dict[int, str]) -> dict[int, str]:
    """Validates and saves updated tier-to-model mappings."""
    current = get_tier_mapping()
    for tier, model_key in new_mapping.items():
        if tier not in (1, 2, 3):
            raise ValueError(f"Invalid tier {tier}. Must be 1, 2, or 3.")
        if model_key not in MODEL_REGISTRY:
            raise ValueError(f"Unknown model key '{model_key}'. Valid keys: {list(MODEL_REGISTRY.keys())}")
        current[tier] = model_key
    with open(ROUTING_CONFIG_FILE, "w", encoding="utf-8") as f:
        json.dump({str(k): v for k, v in current.items()}, f, indent=2)
    return current


def route_with_metadata(prompt: str, auto_escalate: bool = False, wait_for_async: bool = False) -> dict | None:
    """Routes a prompt and returns both the generated text and rich decision metadata."""
    tier_map = get_tier_mapping()
    features = extract_prompt_features(prompt)
    features_df = pd.DataFrame([features])

    predicted_tier = int(clf.predict(features_df)[0])
    probabilities = clf.predict_proba(features_df)[0]
    confidence = round(float(max(probabilities)), 4)

    model_key = tier_map.get(predicted_tier, DEFAULT_TIER_TO_MODEL[str(predicted_tier)])
    model_config = MODEL_REGISTRY[model_key]
    reasons = [
        f"Classifier predicted Tier {predicted_tier} with {confidence * 100:.1f}% confidence "
        f"(words={features.get('word_count', 0)}, code={bool(features.get('has_code', 0))}, reasoning={bool(features.get('has_reasoning_keywords', 0))})."
    ]

    try:
        response = send_request(prompt, model_config)
    except Exception as e:
        reasons.append(f"Primary model '{model_config.model_id}' unavailable ({type(e).__name__}); failed over to backup.")
        try:
            model_key = FALLBACK_MAP[model_key]
            model_config = MODEL_REGISTRY[model_key]
            response = send_request(prompt, model_config)
        except Exception:
            return None

    final_output = response.output_text
    final_model = response.model_id
    total_cost = response.cost
    total_latency = response.latency
    escalated = False
    quality_score = None

    if predicted_tier == 3:
        quality_score = 5
        reasons.append("Directly routed to highest-capability Tier-3 model.")
        log_request(
            prompt=prompt,
            complexity_tier=predicted_tier,
            routed_model=final_model,
            input_tokens=response.input_tokens,
            output_tokens=response.output_tokens,
            actual_cost=total_cost,
            latency=total_latency,
            quality_score=quality_score,
            escalated=False
        )
    elif auto_escalate:
        try:
            use_case = detect_use_case(prompt)
            gold_config = MODEL_REGISTRY["tier3-complex"]
            gold_res = send_request(prompt, gold_config)
            score, reason = judge_quality(prompt, response.output_text, gold_res.output_text, use_case)

            if score < 4:
                cost_delta = round(gold_res.cost - response.cost, 6)
                quality_gap = 5 - score
                total_cost = round(response.cost + gold_res.cost, 6)
                total_latency = round(response.latency + gold_res.latency, 4)
                final_output = gold_res.output_text
                final_model = gold_res.model_id
                escalated = True
                quality_score = 5
                reasons.append(f"Auto-escalated from {response.model_id} to {gold_res.model_id} (judge score {score}/5 < 4).")

                append_json_log(ESCALATION_LOG_FILE, {
                    "timestamp": datetime.now().isoformat(),
                    "prompt": prompt,
                    "original_model": response.model_id,
                    "escalated_model": gold_res.model_id,
                    "cost_delta_usd": cost_delta,
                    "quality_gap": quality_gap,
                    "reason": reason
                })
                log_request(
                    prompt=prompt,
                    complexity_tier=predicted_tier,
                    routed_model=final_model,
                    input_tokens=gold_res.input_tokens,
                    output_tokens=gold_res.output_tokens,
                    actual_cost=total_cost,
                    latency=total_latency,
                    quality_score=quality_score,
                    escalated=True
                )
            else:
                quality_score = score
                reasons.append(f"Synchronous quality check passed ({score}/5); kept {response.model_id}.")
                log_request(
                    prompt=prompt,
                    complexity_tier=predicted_tier,
                    routed_model=final_model,
                    input_tokens=response.input_tokens,
                    output_tokens=response.output_tokens,
                    actual_cost=total_cost,
                    latency=total_latency,
                    quality_score=quality_score,
                    escalated=False
                )
        except Exception as esc_err:
            reasons.append(f"Auto-escalation check skipped due to timeout ({type(esc_err).__name__}).")
            log_request(
                prompt=prompt,
                complexity_tier=predicted_tier,
                routed_model=final_model,
                input_tokens=response.input_tokens,
                output_tokens=response.output_tokens,
                actual_cost=total_cost,
                latency=total_latency,
                quality_score=None,
                escalated=False
            )
    else:
        row_id = log_request(
            prompt=prompt,
            complexity_tier=predicted_tier,
            routed_model=final_model,
            input_tokens=response.input_tokens,
            output_tokens=response.output_tokens,
            actual_cost=total_cost,
            latency=total_latency,
            quality_score=None,
            escalated=False
        )
        reasons.append("Queued asynchronous background quality verification against Tier-3.")
        audit_thread = queue_async_verification(
            prompt, response.output_text, response.model_id, predicted_tier, row_id
        )
        if wait_for_async:
            audit_thread.join()

    gpt4o_baseline = calculate_gpt4o_cost(response.input_tokens, response.output_tokens)
    saved_usd = round(max(0.0, gpt4o_baseline - total_cost), 6)

    return {
        "output_text": final_output,
        "selected_model": final_model,
        "tier_key": model_key,
        "predicted_tier": predicted_tier,
        "confidence": confidence,
        "escalated": escalated,
        "quality_score": quality_score,
        "latency_sec": total_latency,
        "tokens": {
            "input_tokens": response.input_tokens,
            "output_tokens": response.output_tokens,
            "total_tokens": response.tokens_used
        },
        "cost": {
            "actual_usd": total_cost,
            "gpt4o_baseline_usd": gpt4o_baseline,
            "saved_usd": saved_usd
        },
        "selection_reason": " ".join(reasons)
    }


def route_and_execute(prompt: str, auto_escalate: bool = False, wait_for_async: bool = True):
    """Backward-compatible wrapper for CLI scripts and Streamlit dashboard."""
    result = route_with_metadata(prompt, auto_escalate=auto_escalate, wait_for_async=wait_for_async)
    if not result:
        return None
    print(f"\nPrompt: '{prompt}'")
    print(f"-> Predicted Complexity: Tier {result['predicted_tier']} | Selected: {result['selected_model']}")
    print(f"-> Latency: {result['latency_sec']}s | Cost: ${result['cost']['actual_usd']:.6f} (Saved ${result['cost']['saved_usd']:.6f} vs GPT-4o)")
    print(f"-> Reason: {result['selection_reason']}")
    return result["output_text"]