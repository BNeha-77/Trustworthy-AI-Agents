
from core.vector_database import ResearchVectorDatabase
from agents.generation_agent import GenerationAgent


print("Loading research database...")

database = ResearchVectorDatabase()

database.load()


question = input(
    "\nEnter your research question: "
)


print("\nRetrieving research evidence...")

evidence = database.search(
    question,
    top_k=5
)


if not evidence:

    print("No relevant evidence found.")

else:

    print("Retrieved", len(evidence), "passages.")

    print("\nGenerating evidence-based answer...")

    agent = GenerationAgent()

    answer = agent.generate_answer(
        question,
        evidence
    )

    print("\n========== AI ANSWER ==========")

    print(answer)

    print("\n========== RETRIEVED SOURCES ==========")

    for item in evidence:

        print(
            item["source"],
            "| Page:",
            item["page"]
        )
