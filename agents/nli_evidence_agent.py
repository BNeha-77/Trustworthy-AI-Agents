
import numpy as np
from sentence_transformers import CrossEncoder


class NLIEvidenceAgent:

    LABELS = {
        0: "CONTRADICTS",
        1: "SUPPORTS",
        2: "UNCLEAR"
    }

    def __init__(self, confidence_threshold=0.80):

        print("Loading NLI evidence classifier...")

        self.model = CrossEncoder(
            "cross-encoder/nli-deberta-v3-small",
            device="cpu",
            max_length=512
        )

        self.confidence_threshold = confidence_threshold

        print("NLI evidence classifier ready.")

    def classify_batch(self, claim, evidence):

        if not evidence:
            return {
                "claim": claim,
                "evidence_results": [],
                "status": "INSUFFICIENT EVIDENCE"
            }

        valid_items = [
            item for item in evidence
            if item.get("text", "").strip()
        ]

        if not valid_items:
            return {
                "claim": claim,
                "evidence_results": [],
                "status": "INSUFFICIENT EVIDENCE"
            }

        pairs = [
            (item["text"], claim)
            for item in valid_items
        ]

        logits = np.asarray(
            self.model.predict(
                pairs,
                batch_size=8,
                show_progress_bar=False
            )
        )

        probabilities = np.exp(
            logits - np.max(logits, axis=1, keepdims=True)
        )

        probabilities /= probabilities.sum(
            axis=1,
            keepdims=True
        )

        results = []

        for i, item in enumerate(valid_items):

            predicted_index = int(
                np.argmax(probabilities[i])
            )

            confidence = float(
                probabilities[i][predicted_index]
            )

            label = self.LABELS[predicted_index]

            # Abstain when the prediction is not sufficiently confident.
            if confidence < self.confidence_threshold:
                label = "UNCLEAR"

            results.append({
                "evidence_id": f"E{i + 1}",
                "label": label,
                "confidence": round(confidence, 4),
                "probabilities": {
                    self.LABELS[j]: round(
                        float(probabilities[i][j]), 4
                    )
                    for j in range(3)
                },
                "source": item.get("source", "UNKNOWN"),
                "page": item.get("page", "UNKNOWN"),
                "text": item["text"]
            })

        summary = {
            "supports": 0,
            "contradicts": 0,
            "unclear": 0
        }

        for result in results:
            summary[result["label"].lower()] += 1

        status = (
            "ANALYSIS COMPLETED"
            if summary["supports"] or summary["contradicts"]
            else "INSUFFICIENT EVIDENCE"
        )

        return {
            "claim": claim,
            "evidence_results": results,
            "summary": summary,
            "status": status
        }

