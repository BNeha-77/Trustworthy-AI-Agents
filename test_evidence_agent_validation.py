
from core.vector_database import ResearchVectorDatabase
from agents.evidence_analysis_agent import EvidenceAnalysisAgent


claims = [
    "Using more samples increases the computational costs of sample-based SelfCheckGPT methods.",
    "SelfCheckGPT with unigram (max) is described as the least computationally expensive method."
]

print("Loading research database...")

database = ResearchVectorDatabase()
database.load()

agent = EvidenceAnalysisAgent()

for number, claim in enumerate(claims, start=1):

    print("\n" + "=" * 65)
    print(f"CLAIM {number}: {claim}")

    evidence = database.search(claim, top_k=5)

    print("\nRetrieved passages:", len(evidence))
    for i, item in enumerate(evidence, start=1):
        print(f"\n--- E{i} | PAGE {item.get('page')} ---")
        print(repr(item.get("text", "")))

    result = agent.analyze_evidence(claim, evidence)

    print("\nVALIDATED EVIDENCE ANALYSIS:")
    print(result)

print("\nValidation testing completed.")
