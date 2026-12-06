import time
import requests
import pandas as pd

API_URL = "http://localhost:8000/v1/completions"
STATS_URL = "http://localhost:8000/v1/stats"

# Load diverse prompts from your existing labeled dataset
df = pd.read_csv("labeled_dataset.csv")
prompts = df["prompt"].dropna().tolist()

# Repeat/sample to reach 600 prompts across easy, medium, and hard tiers
target_count = 600
test_prompts = (prompts * ((target_count // len(prompts)) + 1))[:target_count]

print(f"Starting load test with {len(test_prompts)} prompts...")
success, failed = 0, 0
start_time = time.time()

for idx, prompt in enumerate(test_prompts, start=1):
    try:
        resp = requests.post(
            API_URL,
            json={"messages": [{"role": "user", "content": prompt}], "auto_escalate": True},
            timeout=30
        )
        if resp.status_code == 200:
            success += 1
        else:
            failed += 1
    except Exception as e:
        failed += 1

    if idx % 50 == 0:
        print(f"Progress: {idx}/{len(test_prompts)} | Success: {success} | Failed: {failed}")

    # Small delay to respect Groq/Gemini free-tier rate limits (RPM)
    time.sleep(0.5)

elapsed = round(time.time() - start_time, 2)
final_stats = requests.get(STATS_URL).json()

print("\n=== LOAD TEST COMPLETE ===")
print(f"Total Time: {elapsed}s | Success: {success} | Failed: {failed}")
print("Final Cost & Quality Stats:", final_stats)