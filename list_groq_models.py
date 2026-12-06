import os
from dotenv import load_dotenv
from groq import Groq

load_dotenv()
api_key = os.getenv("GROQ_API_KEY")

if not api_key:
    print("GROQ_API_KEY is missing from .env file!")
else:
    client = Groq(api_key=api_key)
    try:
        models = client.models.list()
        print("Available Groq Models for your key:")
        for model in models.data:
            print(f" - {model.id}")
    except Exception as e:
        print(f"Error fetching models: {e}")