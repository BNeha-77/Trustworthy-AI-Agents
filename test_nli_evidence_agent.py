
from core.vector_database import ResearchVectorDatabase
from agents.nli_evidence_agent import NLIEvidenceAgent


def main():

    print("\nLoading research database...")

    database = ResearchVectorDatabase()
    database.load()

    print("\nInitializing NLI Evidence Agent...")

    agent = NLIEvidenceAgent()

    claims = [
        (
            "Using more samples increases the computational "
            "costs of sample-based SelfCheckGPT methods."
        ),
        (
            "SelfCheckGPT with unigram (max) is described "
            "as the least computationally expensive method."
        )
    ]

    for claim_number, claim in enumerate(claims, start=1):

        print("\n" + "=" * 65)
        print(f"CLAIM {claim_number}: {claim}")
        print("=" * 65)

        print("\nRetrieving academic evidence...")

        evidence = database.search(claim, top_k=5)

        if not evidence:
            print("No evidence retrieved.")
            continue

        print(f"Retrieved {len(evidence)} passages.")

        print("\nRunning batch NLI classification...")

        results = agent.classify_batch(claim, evidence)

        for item in results["evidence_results"]:

            print("\n" + "-" * 55)

            print(
                f"EVIDENCE: {item['evidence_id']}"
            )

            print(
                f"LABEL: {item['label']}"
            )

            print(
                f"CONFIDENCE: {item['confidence']}"
            )

            print(
                f"SOURCE: {item['source']}"
            )

            print(
                f"PAGE: {item['page']}"
            )

            print("PROBABILITIES:")

            for label, score in item["probabilities"].items():
                print(f"  {label}: {score}")

            print("PASSAGE:")
            print(item["text"])

        print("\nEVIDENCE SUMMARY:")

        for label, count in results["summary"].items():
            print(f"{label.upper()}: {count}")

        print(f"STATUS: {results['status']}")

    print("\n" + "=" * 65)
    print("NLI EVIDENCE INTEGRATION TEST COMPLETED")
    print("=" * 65)


if __name__ == "__main__":
    main()
