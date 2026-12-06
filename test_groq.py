import os
from dotenv import load_dotenv
from groq import Groq

load_dotenv()
client = Groq(api_key=os.getenv("GROQ_API_KEY"))

for model_id in ["llama-3.1-8b-instant", "llama-3.3-70b-versatile"]:
    try:
        res = client.chat.completions.create(
            model=model_id,
            messages=[{"role": "user", "content": "Ping"}]
        )
        print(f"Success: {model_id} responded -> '{res.choices[0].message.content.strip()}'")
    except Exception as e:
        print(f"Failed {model_id}: {e}")