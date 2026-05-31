import os
import requests
from dotenv import load_dotenv

load_dotenv()


def polish_message(raw_text: str) -> str:
    api_key = os.getenv("OPENROUTER_API_KEY")
    model = os.getenv("OPENROUTER_MODEL", "openai/gpt-4o-mini")

    if not api_key:
        return raw_text

    try:
        response = requests.post(
            "https://openrouter.ai/api/v1/chat/completions",
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
                "HTTP-Referer": "http://localhost",
                "X-Title": "SignSpeak AI",
            },
            json={
                "model": model,
                "messages": [
                    {
                        "role": "system",
                        "content": (
                            "Turn short gesture-generated phrases into natural, concise chat messages. "
                            "Preserve the meaning. Do not add extra facts. Keep it under 25 words."
                        ),
                    },
                    {"role": "user", "content": raw_text},
                ],
                "temperature": 0.4,
                "max_tokens": 80,
            },
            timeout=15,
        )
        response.raise_for_status()
        return response.json()["choices"][0]["message"]["content"].strip()
    except Exception:
        return raw_text
