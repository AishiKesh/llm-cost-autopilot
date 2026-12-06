import sqlite3
import time
import uuid
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from config import MODEL_REGISTRY
from logger import DB_FILE, init_db
from router import route_with_metadata, get_tier_mapping, update_tier_mapping

app = FastAPI(
    title="LLM Cost Autopilot API",
    description="Intelligent multi-tier LLM routing service with async quality verification and cost telemetry.",
    version="1.0.0"
)

@app.on_event("startup")
def startup_event():
    init_db()

# --- Pydantic Schemas ---
class ChatMessage(BaseModel):
    role: str = Field(..., example="user")
    content: str = Field(..., example="Write a Python function to reverse a linked list.")

class ChatCompletionRequest(BaseModel):
    messages: list[ChatMessage]
    auto_escalate: bool = Field(
        default=False,
        description="Enable synchronous real-time quality gate before returning response."
    )

class RoutingConfigUpdate(BaseModel):
    tier_1: str | None = Field(default=None, example="tier1-cheap")
    tier_2: str | None = Field(default=None, example="tier2-backup")
    tier_3: str | None = Field(default=None, example="tier3-complex")

# --- Endpoints ---
@app.get("/health")
def health_check():
    return {"status": "healthy", "service": "llm-cost-autopilot"}

@app.post("/v1/completions")
def create_chat_completion(request: ChatCompletionRequest):
    if not request.messages:
        raise HTTPException(status_code=400, detail="The 'messages' list cannot be empty.")

    # Extract latest user message (or concatenate conversation context)
    user_messages = [m.content for m in request.messages if m.role == "user"]
    prompt = user_messages[-1] if user_messages else request.messages[-1].content

    result = route_with_metadata(
        prompt=prompt,
        auto_escalate=request.auto_escalate,
        wait_for_async=False  # Non-blocking async audit in production API
    )
    if result is None:
        raise HTTPException(status_code=503, detail="All upstream LLM providers timed out.")

    return {
        "id": f"chatcmpl-{uuid.uuid4().hex[:12]}",
        "object": "chat.completion",
        "created": int(time.time()),
        "model": result["selected_model"],
        "choices": [
            {
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": result["output_text"]
                },
                "finish_reason": "stop"
            }
        ],
        "usage": result["tokens"],
        "routing_metadata": {
            "selected_model": result["selected_model"],
            "tier_key": result["tier_key"],
            "predicted_tier": result["predicted_tier"],
            "classifier_confidence": result["confidence"],
            "escalated": result["escalated"],
            "latency_sec": result["latency_sec"],
            "cost": result["cost"],
            "why": result["selection_reason"]
        }
    }

@app.get("/v1/models")
def list_models():
    current_mapping = get_tier_mapping()
    models_list = []
    for key, cfg in MODEL_REGISTRY.items():
        assigned_tiers = [t for t, m_key in current_mapping.items() if m_key == key]
        models_list.append({
            "registry_key": key,
            "provider": cfg.provider,
            "model_id": cfg.model_id,
            "quality_tier": cfg.quality_tier,
            "assigned_complexity_tiers": assigned_tiers,
            "pricing_per_1m_tokens_usd": {
                "input": cfg.input_cost_per_m,
                "output": cfg.output_cost_per_m
            },
            "expected_latency_sec": cfg.avg_latency_sec
        })
    return {
        "active_tier_mapping": current_mapping,
        "models": models_list
    }

@app.get("/v1/stats")
def get_cost_stats():
    init_db()
    conn = sqlite3.connect(DB_FILE)
    cur = conn.cursor()
    cur.execute("""
        SELECT
            COUNT(*) as total_requests,
            COALESCE(SUM(actual_cost), 0.0) as total_actual_cost,
            COALESCE(SUM(gpt4o_cost), 0.0) as total_gpt4o_cost,
            COALESCE(AVG(latency), 0.0) as avg_latency,
            COALESCE(AVG(quality_score), 0.0) as avg_quality_score,
            COALESCE(SUM(escalated), 0) as total_escalated
        FROM request_logs
    """)
    row = cur.fetchone()

    cur.execute("SELECT routed_model, COUNT(*) FROM request_logs GROUP BY routed_model")
    model_breakdown = {r[0]: r[1] for r in cur.fetchall()}
    conn.close()

    total_req, actual_cost, gpt4o_cost, avg_lat, avg_qual, total_esc = row
    saved_usd = max(0.0, gpt4o_cost - actual_cost)
    reduction_pct = ((gpt4o_cost - actual_cost) / gpt4o_cost * 100) if gpt4o_cost > 0 else 0.0

    return {
        "total_requests": total_req,
        "actual_spend_usd": round(actual_cost, 6),
        "gpt4o_baseline_spend_usd": round(gpt4o_cost, 6),
        "total_saved_usd": round(saved_usd, 6),
        "cost_reduction_percentage": round(reduction_pct, 2),
        "average_latency_sec": round(avg_lat, 4),
        "average_quality_score": round(avg_qual, 2),
        "escalation_rate_percentage": round((total_esc / total_req * 100) if total_req > 0 else 0.0, 2),
        "model_distribution": model_breakdown
    }

@app.put("/v1/routing-config")
def update_routing_configuration(payload: RoutingConfigUpdate):
    updates = {}
    if payload.tier_1 is not None:
        updates[1] = payload.tier_1
    if payload.tier_2 is not None:
        updates[2] = payload.tier_2
    if payload.tier_3 is not None:
        updates[3] = payload.tier_3

    if not updates:
        raise HTTPException(status_code=400, detail="Provide at least one tier mapping (tier_1, tier_2, or tier_3).")

    try:
        updated_map = update_tier_mapping(updates)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))

    return {
        "message": "Routing configuration updated live without redeployment.",
        "active_tier_mapping": updated_map
    }