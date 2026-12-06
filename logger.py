import hashlib
import sqlite3
from datetime import datetime

DB_FILE = "router_audit.db"

# GPT-4o Standard API Pricing ($2.50 / 1M input tokens, $10.00 / 1M output tokens)
GPT4O_INPUT_PER_M = 2.50
GPT4O_OUTPUT_PER_M = 10.00

def init_db():
    """Creates the SQLite audit table if it does not already exist."""
    conn = sqlite3.connect(DB_FILE)
    cur = conn.cursor()
    cur.execute("""
        CREATE TABLE IF NOT EXISTS request_logs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp TEXT NOT NULL,
            prompt_hash TEXT NOT NULL,
            complexity_tier INTEGER NOT NULL,
            routed_model TEXT NOT NULL,
            input_tokens INTEGER DEFAULT 0,
            output_tokens INTEGER DEFAULT 0,
            actual_cost REAL NOT NULL,
            gpt4o_cost REAL NOT NULL,
            latency REAL NOT NULL,
            quality_score INTEGER,
            escalated INTEGER NOT NULL
        )
    """)
    conn.commit()
    conn.close()

def hash_prompt(prompt: str) -> str:
    """Returns a short SHA-256 hash of the prompt for privacy-safe audit logging."""
    return hashlib.sha256(prompt.encode("utf-8")).hexdigest()[:16]

def calculate_gpt4o_cost(input_tokens: int, output_tokens: int) -> float:
    """Computes what the exact same token count would have cost using GPT-4o."""
    cost = (
        (input_tokens / 1_000_000) * GPT4O_INPUT_PER_M +
        (output_tokens / 1_000_000) * GPT4O_OUTPUT_PER_M
    )
    return round(cost, 6)

def log_request(
    prompt: str,
    complexity_tier: int,
    routed_model: str,
    input_tokens: int,
    output_tokens: int,
    actual_cost: float,
    latency: float,
    quality_score: int | None = None,
    escalated: bool = False
) -> int:
    """Inserts a completed routing request into SQLite and returns its row ID."""
    init_db()
    conn = sqlite3.connect(DB_FILE)
    cur = conn.cursor()
    gpt4o_cost = calculate_gpt4o_cost(input_tokens, output_tokens)

    cur.execute("""
        INSERT INTO request_logs (
            timestamp, prompt_hash, complexity_tier, routed_model,
            input_tokens, output_tokens, actual_cost, gpt4o_cost,
            latency, quality_score, escalated
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    """, (
        datetime.now().isoformat(),
        hash_prompt(prompt),
        complexity_tier,
        routed_model,
        input_tokens,
        output_tokens,
        round(actual_cost, 6),
        gpt4o_cost,
        round(latency, 4),
        quality_score,
        1 if escalated else 0
    ))
    row_id = cur.lastrowid
    conn.commit()
    conn.close()
    return row_id

def update_quality_score(row_id: int, score: int):
    """Updates the quality score once the async background verifier finishes."""
    if row_id is None:
        return
    init_db()
    conn = sqlite3.connect(DB_FILE)
    cur = conn.cursor()
    cur.execute(
        "UPDATE request_logs SET quality_score = ? WHERE id = ?",
        (score, row_id)
    )
    conn.commit()
    conn.close()