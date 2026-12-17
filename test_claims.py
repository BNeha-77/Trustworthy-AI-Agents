
from agents.claim_extraction_agent import ClaimExtractionAgent

answer = """
SelfCheckGPT is limited by its inability to capture
complex patterns in input data, its reliance on
external knowledge, and its high computational cost.
"""

agent = ClaimExtractionAgent()

print("Extracting factual claims...")

claims = agent.extract_claims(answer)

print("\n========== EXTRACTED CLAIMS ==========")
print(claims)
