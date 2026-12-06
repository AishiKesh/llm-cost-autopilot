import pandas as pd

base_prompts = [
    # --- TIER 1: Simple (Reformatting, basic extraction, direct factual Q&A) ---
    ("What is the capital of France?", 1),
    ("Fix grammar: Her go to school yesterday morning.", 1),
    ("Extract the city name: I relocated to Agartala last year.", 1),
    ("Convert 'hello world' to uppercase.", 1),
    ("What is 18 multiplied by 7?", 1),
    ("Translate to Hindi: Good morning, how are you?", 1),
    ("Extract the email address: Please contact support at help@company.com.", 1),
    ("Format this date into YYYY-MM-DD: November 22, 2026.", 1),
    ("Who wrote the play Macbeth?", 1),
    ("What is the boiling point of water at sea level?", 1),

    # --- TIER 2: Moderate (Summarization, classification, structured analysis with context) ---
    ("Summarize this article in 3 bullet points: Quantum computing uses qubits to perform calculations...", 2),
    ("Classify these customer reviews into Positive, Neutral, or Negative: 'Great battery life, slow delivery.'", 2),
    ("Compare the key differences between SQL and NoSQL databases in a markdown table.", 2),
    ("Analyze the sentiment and main complaint in this support ticket: 'My order #402 arrived damaged.'", 2),
    ("Rephrase the following paragraph for an executive summary without losing key metrics.", 2),
    ("Extract all person names, organizations, and dates from this contract text in JSON format.", 2),
    ("Evaluate the pros and cons of monolithic vs microservices architecture.", 2),
    ("Categorize these expenses into Food, Travel, or Utilities: Uber ride, Swiggy order, Electricity bill.", 2),
    ("Summarize the key findings of this research abstract in under 50 words.", 2),
    ("Compare REST APIs and GraphQL based on data fetching and caching.", 2),

    # --- TIER 3: Complex (Multi-step reasoning, coding, math derivations, creative generation) ---
    ("Write a Python function to find the longest palindromic substring in O(N) time using Manacher's algorithm.", 3),
    ("Solve for x: 3x^2 + 5x - 12 = 0 and explain every step of the quadratic formula.", 3),
    ("Write a short sci-fi story about an autonomous AI discovering consciousness on a deep-space station.", 3),
    ("Design a scalable microservice architecture for a high-traffic e-commerce checkout system.", 3),
    ("Derive the Fast Fourier Transform butterfly diagram logic for N=8.", 3),
    ("Write a complete FastAPI endpoint with JWT authentication, Pydantic validation, and SQLite integration.", 3),
    ("Compare transformer self-attention with recurrent neural network sequence modeling mathematically.", 3),
    ("Debug this asynchronous Python worker script that causes a memory leak during PDF batch processing.", 3),
    ("Write an optimized PostgreSQL query using window functions to calculate a 7-day rolling revenue average.", 3),
    ("Prove by mathematical induction that 1 + 2 + 3 + ... + n = n(n+1)/2 for all positive integers.", 3)
]

# Expand to 210 labeled examples using realistic variations
variations = [
    "",
    " Answer directly.",
    " Please keep the response clear.",
    " Follow the instructions strictly.",
    " Be concise and accurate.",
    " Provide a well-structured output.",
    " Do not include extra filler."
]

dataset = []
for prompt, tier in base_prompts:
    for var in variations:
        dataset.append((prompt + var, tier))

df = pd.DataFrame(dataset, columns=["prompt", "tier"])
df.to_csv("labeled_dataset.csv", index=False)
print(f"Successfully generated {len(df)} labeled examples in 'labeled_dataset.csv'!")