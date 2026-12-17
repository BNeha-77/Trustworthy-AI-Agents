
from core.llm_client import LocalLLM


class ClaimExtractionAgent:

    def __init__(self):
        self.llm = LocalLLM()

    def extract_claims(self, answer):

        prompt = f"""
You are a factual claim extraction system.

Extract every individual factual claim
from the answer below.

Rules:
1. Extract only factual claims.
2. Split compound statements into separate claims.
3. Do not add new information.
4. Return one claim per line.
5. Number each claim.

Answer:
{answer}

Extracted claims:
"""

        response = self.llm.generate(prompt)

        return response
