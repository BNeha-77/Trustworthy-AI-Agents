
from pathlib import Path

from core.pdf_processor import process_pdf
from core.vector_database import ResearchVectorDatabase


PDF_PATH = Path("data/raw_papers/sample.pdf")

print("\nSTEP 1: Processing research paper...")

chunks = process_pdf(PDF_PATH)

print("Total chunks extracted:", len(chunks))


print("\nSTEP 2: Creating FAISS database...")

database = ResearchVectorDatabase()

database.build(chunks)


print("\nSTEP 3: Searching research paper...")

question = input("\nEnter your research question: ")

results = database.search(question, top_k=5)


print("\n========== SEARCH RESULTS ==========")

for number, result in enumerate(results, start=1):

    print(f"\nRESULT {number}")

    print("Source:", result["source"])
    print("Page:", result["page"])

    print(
        "Similarity:",
        round(result["similarity"], 4)
    )

    print("\nEvidence:")
    print(result["text"][:700])

    print("-" * 60)
