
from core.vector_database import ResearchVectorDatabase


claims = [
    "Using more samples increases the computational costs of sample-based SelfCheckGPT methods.",
    "SelfCheckGPT with unigram (max) is described as the least computationally expensive method."
]

print("Loading research database...")

database = ResearchVectorDatabase()
database.load()

for number, claim in enumerate(claims, start=1):

    print("\n" + "=" * 70)
    print(f"CLAIM {number}: {claim}")

    evidence = database.search(claim, top_k=5)

    print("\nRetrieved evidence count:", len(evidence))

    for i, item in enumerate(evidence, start=1):

        print(f"\nEVIDENCE E{i}")
        print("Source:", item["source"])
        print("Page:", item["page"])
        print("Similarity:", round(item["similarity"], 4))
        print("Text:")
        print(item["text"])

        print("-" * 70)

print("\nRetrieval inspection completed.")
