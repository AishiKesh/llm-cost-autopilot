import re

def extract_prompt_features(prompt: str) -> dict:
    prompt_lower = prompt.lower()
    words = prompt.split()

    # 1. Token / Length metrics
    word_count = len(words)
    char_count = len(prompt)
    # Rough token approximation (~1.3 tokens per word)
    estimated_tokens = int(word_count * 1.3)

    # 2. Instruction keywords (Moderate vs Complex signals)
    moderate_keywords = ["summarize", "classify", "categorize", "analyze", "compare", "extract", "rephrase", "evaluate"]
    complex_keywords = ["code", "python", "sql", "function", "algorithm", "solve", "derive", "proof", "architect", "design", "story", "essay", "debug"]

    has_moderate_instr = 1 if any(w in prompt_lower for w in moderate_keywords) else 0
    has_complex_instr = 1 if any(w in prompt_lower for w in complex_keywords) else 0

    # 3. Number of constraints (rules or restrictions in the prompt)
    constraint_patterns = [
        r"\bmust\b", r"\bonly\b", r"\bwithout\b", r"\blimit\b", r"\bmax\b",
        r"\bstrictly\b", r"\bstep-by-step\b", r"\bbullet points\b", r"\bconcise\b",
        r"\bunder \d+\b", r"\bat least\b", r"\bdo not\b", r"\bdon't\b"
    ]
    constraint_count = sum(1 for pat in constraint_patterns if re.search(pat, prompt_lower))

    # 4. Whether context is provided (e.g., pasted text after a colon, quotes, or multi-line input)
    has_context = 1 if (":" in prompt and word_count > 8) or ('"' in prompt) or ("\n" in prompt) or ("..." in prompt) else 0

    # 5. Output format complexity (requests for structured data, tables, or code blocks)
    format_keywords = ["json", "xml", "csv", "table", "markdown", "sql", "yaml", "html", "schema", "```"]
    has_complex_format = 1 if any(f in prompt_lower for f in format_keywords) else 0

    return {
        "estimated_tokens": estimated_tokens,
        "char_count": char_count,
        "has_moderate_instr": has_moderate_instr,
        "has_complex_instr": has_complex_instr,
        "constraint_count": constraint_count,
        "has_context": has_context,
        "has_complex_format": has_complex_format
    }