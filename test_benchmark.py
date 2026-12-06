import json
from config import MODEL_REGISTRY
from interface import send_request

test_prompts = [
    "Capital of France?",
    "Extract names: John works at Google in NYC.",
    "Summarize: Quantum computing harnesses quantum mechanics to solve complex problems faster...",
    "Write a Python function to check for palindromes.",
    "Explain the difference between TCP and UDP in simple terms.",
    "Fix grammar: Her go to school yesterday morning.",
    "Convert this JSON to XML format: {'name': 'Alice', 'age': 25}",
    "What are three key benefits of exercise?",
    "Solve for x: 3x + 15 = 45.",
    "Translate to Spanish: Hello, how can I help you today?"
]

results = []

for model_key, model_config in MODEL_REGISTRY.items():
    print(f"Testing model: {model_key} ({model_config.provider})...")
    for prompt in test_prompts:
        try:
            res = send_request(prompt, model_config)
            results.append({
                "model_id": res.model_id,
                "provider": model_config.provider,
                "prompt": prompt,
                "latency_sec": res.latency,
                "tokens_used": res.tokens_used,
                "cost_usd": res.cost,
                "output": res.output_text[:50].replace("\n", " ") + "..."
            })
        except Exception as e:
            print(f"Error testing {model_key}: {e}")

# Save baseline benchmark results
with open("baseline_results.json", "w") as f:
    json.dump(results, f, indent=2)

print("Phase 1 benchmark complete! Saved outputs to baseline_results.json.")