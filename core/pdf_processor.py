
import re
from pathlib import Path
from pypdf import PdfReader


def clean_pdf_text(text):

    # Fix words split across PDF line breaks.
    text = re.sub(r"(\w+)-\s*\n\s*(\w+)", r"\1\2", text)

    # Replace remaining line breaks with spaces.
    text = text.replace("\n", " ")

    # Normalize multiple spaces.
    text = re.sub(r"\s+", " ", text)

    return text.strip()


def extract_text_from_pdf(pdf_path):

    pdf_path = Path(pdf_path)

    if not pdf_path.exists():
        raise FileNotFoundError(f"PDF not found: {pdf_path}")

    reader = PdfReader(str(pdf_path))
    pages = []

    for page_number, page in enumerate(reader.pages, start=1):

        text = page.extract_text() or ""
        text = clean_pdf_text(text)

        if text:
            pages.append({
                "text": text,
                "page": page_number,
                "source": pdf_path.name
            })

    return pages


def split_into_chunks(pages, chunk_size=1200, overlap=200):

    chunks = []

    for page in pages:

        text = page["text"]

        sentences = re.split(
            r"(?<=[.!?])\s+",
            text
        )

        current_chunk = []
        current_length = 0

        for sentence in sentences:

            sentence = sentence.strip()

            if not sentence:
                continue

            # Handle sentences longer than the chunk size.
            if len(sentence) > chunk_size:

                if current_chunk:
                    chunks.append({
                        "text": " ".join(current_chunk),
                        "source": page["source"],
                        "page": page["page"]
                    })

                    current_chunk = []
                    current_length = 0

                words = sentence.split()
                current_part = []
                part_length = 0

                for word in words:

                    added_length = len(word) + (
                        1 if current_part else 0
                    )

                    if (
                        part_length + added_length > chunk_size
                        and current_part
                    ):

                        chunks.append({
                            "text": " ".join(current_part),
                            "source": page["source"],
                            "page": page["page"]
                        })

                        current_part = []
                        part_length = 0
                        added_length = len(word)

                    current_part.append(word)
                    part_length += added_length

                if current_part:
                    chunks.append({
                        "text": " ".join(current_part),
                        "source": page["source"],
                        "page": page["page"]
                    })

                continue

            # Save the current chunk when the next sentence exceeds its limit.
            if (
                current_length + len(sentence) + 1 > chunk_size
                and current_chunk
            ):

                chunks.append({
                    "text": " ".join(current_chunk),
                    "source": page["source"],
                    "page": page["page"]
                })

                # Preserve sentence-level overlap.
                overlap_sentences = []
                overlap_length = 0

                for previous in reversed(current_chunk):

                    required_length = len(previous) + 1

                    if overlap_length + required_length > overlap:
                        break

                    overlap_sentences.insert(0, previous)
                    overlap_length += required_length

                current_chunk = overlap_sentences
                current_length = overlap_length

            current_chunk.append(sentence)
            current_length += len(sentence) + 1

        # Save the final remaining chunk on the page.
        if current_chunk:

            chunks.append({
                "text": " ".join(current_chunk),
                "source": page["source"],
                "page": page["page"]
            })

    return chunks


def process_pdf(pdf_path):

    pages = extract_text_from_pdf(pdf_path)

    return split_into_chunks(pages)
