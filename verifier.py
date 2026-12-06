import json
import os
import re
import threading
from datetime import datetime
from config import MODEL_REGISTRY
from interface import send_request
from logger import update_quality_score

FAILURES_FILE = "routing_failures.json"

def detect_use_case(prompt: str) -> str:
    p = prompt.lower()
    if any(w in p for w in ["extract", "json", "xml", "parse", "fields"]):
        return "extraction"
    elif any(w in p for w in ["classify", "categorize", "sentiment", "label"]):
        return "classification"
    return "summarization"

def judge_quality(prompt: str, cheap_output: str, gold_output: str, use_case: str) -> tuple[int, str]:
    judge_config = MODEL_REGISTRY["tier3-complex"]
    rubrics = {
        "extraction": "Did the candidate capture all key fields and entities found in the reference output?",
        "classification": "Does the candidate's classification label match what the reference model concluded?",
        "summarization": "Is the candidate's response accurate, complete, and worthy of a 4/5 or 5/5 score compared to the reference?"
    }

    judge_prompt = f"""You are a strict quality verifier for an LLM router.
Use Case: {use_case}
Criteria: {rubrics[use_case]}

User Prompt: {prompt}
Reference (Tier-3) Output: {gold_output}
Candidate (Routed Model) Output: {cheap_output}

Rate the Candidate Output from 1 to 5 (5 = matches reference quality, 4 = good enough, <=3 = missing key info or incorrect).
Reply strictly in this exact two-line format:
SCORE: <integer 1-5>
REASON: <one concise sentence>"""

    judge_res = send_request(judge_prompt, judge_config)
    match = re.search(r"SCORE:\s*([1-5])", judge_res.output_text)
    score = int(match.group(1)) if match else 3
    return score, judge_res.output_text.strip()

def append_json_log(filepath: str, record: dict):
    records = []
    if os.path.exists(filepath):
        with open(filepath, "r", encoding="utf-8") as f:
            try:
                records = json.load(f)
            except json.JSONDecodeError:
                records = []
    records.append(record)
    with open(filepath, "w", encoding="utf-8") as f:
        json.dump(records, f, indent=2, ensure_ascii=False)

def _async_verification_task(
    prompt: str,
    cheap_output: str,
    original_model: str,
    predicted_tier: int,
    log_row_id: int | None = None
):
    try:
        use_case = detect_use_case(prompt)
        gold_config = MODEL_REGISTRY["tier3-complex"]
        gold_res = send_request(prompt, gold_config)

        score, reason = judge_quality(prompt, cheap_output, gold_res.output_text, use_case)
        update_quality_score(log_row_id, score)

        if score < 4:
            failure_record = {
                "timestamp": datetime.now().isoformat(),
                "prompt": prompt,
                "use_case": use_case,
                "predicted_tier": predicted_tier,
                "correct_tier": 3,
                "original_model": original_model,
                "judge_score": score,
                "quality_gap": 5 - score,
                "reason": reason
            }
            append_json_log(FAILURES_FILE, failure_record)
            print(f"\n[Async Verifier] FAILURE logged (Score: {score}/5) -> Saved to {FAILURES_FILE}")
        else:
            print(f"\n[Async Verifier] PASSED (Score: {score}/5) for prompt: '{prompt[:45]}...'")
    except Exception as e:
        print(f"\n[Async Verifier] Audit skipped due to error: {e}")

def queue_async_verification(
    prompt: str,
    cheap_output: str,
    original_model: str,
    predicted_tier: int,
    log_row_id: int | None = None
) -> threading.Thread:
    t = threading.Thread(
        target=_async_verification_task,
        args=(prompt, cheap_output, original_model, predicted_tier, log_row_id)
    )
    t.start()
    return t