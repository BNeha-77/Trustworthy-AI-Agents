
from core.pdf_processor import process_pdf

chunks = process_pdf("data/raw_papers/sample.pdf")

print("\nPDF PROCESSING VALIDATION")
print("Total chunks:", len(chunks))

for i, chunk in enumerate(chunks):

    text = chunk["text"]

    print("\n" + "=" * 70)
    print(f"CHUNK {i + 1}")
    print("Source:", chunk["source"])
    print("Page:", chunk["page"])
    print("Character count:", len(text))
    print("Starts with:", text[:150])
    print("Ends with:", text[-150:])

    if len(text) > 1200:
        print("WARNING: Chunk exceeds 1200 characters!")

print("\nVALIDATION COMPLETED")
