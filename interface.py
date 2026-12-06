import os
import time
from dataclasses import dataclass
from dotenv import load_dotenv
from config import ModelConfig

from groq import Groq
from google import genai
from google.genai import types

load_dotenv()

groq_client = Groq(
    api_key=os.getenv("GROQ_API_KEY"),
    timeout=25.0,
    max_retries=2
)

gemini_client = genai.Client(
    api_key=os.getenv("GEMINI_API_KEY"),
    http_options=types.HttpOptions(timeout=15_000)
)

@dataclass
class StandardResponse:
    output_text: str
    tokens_used: int
    latency: float
    cost: float
    model_id: str
    input_tokens: int = 0
    output_tokens: int = 0

def send_request(prompt: str, config: ModelConfig) -> StandardResponse:
    start_time = time.time()
    output_text = ""
    input_tokens = 0
    output_tokens = 0

    if config.provider == "groq":
        res = groq_client.chat.completions.create(
            model=config.model_id,
            messages=[{"role": "user", "content": prompt}]
        )
        output_text = res.choices[0].message.content or ""
        input_tokens = res.usage.prompt_tokens
        output_tokens = res.usage.completion_tokens

    elif config.provider == "gemini":
        res = gemini_client.models.generate_content(
            model=config.model_id,
            contents=prompt
        )
        output_text = res.text or ""
        if hasattr(res, "usage_metadata") and res.usage_metadata:
            input_tokens = getattr(res.usage_metadata, "prompt_token_count", 0)
            output_tokens = getattr(res.usage_metadata, "candidates_token_count", 0)
        else:
            input_tokens = len(prompt.split())
            output_tokens = len(output_text.split())

    latency = round(time.time() - start_time, 4)
    cost = (
        (input_tokens / 1_000_000) * config.input_cost_per_m +
        (output_tokens / 1_000_000) * config.output_cost_per_m
    )

    return StandardResponse(
        output_text=output_text,
        tokens_used=input_tokens + output_tokens,
        latency=latency,
        cost=round(cost, 6),
        model_id=config.model_id,
        input_tokens=input_tokens,
        output_tokens=output_tokens
    )