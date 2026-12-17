
from core.vector_database import ResearchVectorDatabase
from agents.claim_verification_agent import ClaimVerificationAgent


claims = [
    "SelfCheckGPT has a high computational cost."
]

print("Loading research database...")

database = ResearchVectorDatabase()
database.load()

verifier = ClaimVerificationAgent()

for number, claim in enumerate(claims, start=1):

    print("\n" + "=" * 60)
    print(f"VERIFYING CLAIM {number}")
    print("Claim:", claim)

    evidence = database.search(claim, top_k=5)

    if not evidence:
        print("No evidence retrieved.")
        continue

    result = verifier.verify_claim(claim, evidence)

    print("\nVERIFICATION RESULT:")
    print(result)

print("\nALL CLAIMS VERIFIED.")
