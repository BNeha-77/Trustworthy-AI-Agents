
import requests


class LocalLLM:

    def __init__(self, model="llama3.2:1b"):
        self.model = model
        self.url = "http://localhost:11434/api/chat"

    def generate(self, prompt):

        payload = {
            "model": self.model,
            "messages": [
                {
                    "role": "user",
                    "content": prompt
                }
            ],
            "stream": False,
            "options": {
                "temperature": 0.1,
                "num_predict": 350
            }
        }

        response = requests.post(
            self.url,
            json=payload,
            timeout=600
        )

        response.raise_for_status()

        return response.json()["message"]["content"]
