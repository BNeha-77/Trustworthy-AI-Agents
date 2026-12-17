
import re
import numpy as np

from core.vector_database import ResearchVectorDatabase
from core.embeddings import EmbeddingModel
from agents.nli_evidence_agent import NLIEvidenceAgent


def split_sentences(text):

    text = text.replace("\n", " ")
    text = re.sub(r"\s+", " ", text)

    sentences = re.split(r"(?<=[.!?])\s+", text)

    return [
        sentence.strip()
        for sentence in sentences
        if len(sentence.strip()) > 20
    ]


def main():

    print("\nLoading research database...")

    database = ResearchVectorDatabase()
    database.load()

    print("\nLoading embedding model...")
    embedding_model = database.embedding_model

    print("\nLoading NLI classifier...")
    agent = NLIEvidenceAgent()

    claims = [
        "Drawing more samples for sample-based methods increases "
        "their computational costs.",

        "SelfCheckGPT with unigram (max) is the least "
        "computationally expensive method."
    ]

    for claim_number, claim in enumerate(claims, start=1):

        print("\n" + "=" * 70)
        print(f"CLAIM {claim_number}: {claim}")

        # STEP 1: Retrieve relevant research passages.
        evidence = database.search(claim, top_k=5)

        candidates = []
        seen = set()

        for item in evidence:

            sentences = split_sentences(item["text"])

            for sentence in sentences:

                key = re.sub(r"\s+", " ", sentence.lower()).strip()

                # Avoid duplicate sentences from overlapping chunks.
                if key in seen:
                    continue

                seen.add(key)

                candidates.append({
                    "text": sentence,
                    "source": item.get("source", "UNKNOWN"),
                    "page": item.get("page", "UNKNOWN")
                })

        if not candidates:
            print("No sentence candidates found.")
            continue

        # STEP 2: Calculate semantic relevance scores.
        claim_vector = embedding_model.encode([claim])

        sentence_texts = [
            item["text"] for item in candidates
        ]

        sentence_vectors = embedding_model.encode(sentence_texts)

        scores = np.dot(
            sentence_vectors,
            claim_vector[0]
        )

        for i, item in enumerate(candidates):
            item["relevance"] = float(scores[i])

        # Rank candidates by semantic relevance.
        candidates.sort(
            key=lambda item: item["relevance"],
            reverse=True
        )

        # Diagnostic shortlist, not a final relevance decision.
        selected = candidates[:12]

        print("\nSTEP 2: TOP RELEVANT EVIDENCE CANDIDATES")

        for number, item in enumerate(selected, start=1):

            print("\n----------------------------------------")
            print("RANK:", number)
            print("PAGE:", item["page"])
            print("RELEVANCE:", round(item["relevance"], 4))
            print("EVIDENCE:", item["text"])

        # STEP 3: Run NLI on the shortlisted candidates.
        pairs = [
            (item["text"], claim)
            for item in selected
        ]

        logits = np.asarray(
            agent.model.predict(
                pairs,
                batch_size=8,
                show_progress_bar=False
            )
        )

        probabilities = np.exp(
            logits - np.max(logits, axis=1, keepdims=True)
        )

        probabilities /= probabilities.sum(
            axis=1, keepdims=True
        )

        labels = {
            0: "CONTRADICTS",
            1: "SUPPORTS",
            2: "UNCLEAR"
        }

        print("\nSTEP 3: NLI CLASSIFICATION")

        for i, item in enumerate(selected):

            predicted = int(np.argmax(probabilities[i]))

            print("\n----------------------------------------")
            print("PAGE:", item["page"])
            print("RELEVANCE:", round(item["relevance"], 4))
            print("NLI LABEL:", labels[predicted])
            print("NLI SCORES:", np.round(probabilities[i], 4))
            print("EVIDENCE:", item["text"])

    print("\nRELEVANCE + NLI DIAGNOSTIC COMPLETED")


if __name__ == "__main__":
    main()
