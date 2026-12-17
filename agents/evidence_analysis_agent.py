
import re

from core.llm_client import LocalLLM


class EvidenceAnalysisAgent:

    ALLOWED_LABELS = {
        "SUPPORTS",
        "CONTRADICTS",
        "IRRELEVANT",
        "UNCLEAR"
    }

    def __init__(self):
        self.llm = LocalLLM(model="qwen2.5:3b")

    @staticmethod
    def normalize_text(text):
        """Normalize PDF line breaks, hyphenation and whitespace."""

        text = re.sub(r"-\s*\n\s*", "", text)
        text = " ".join(text.split()).casefold()

        return text

    def analyze_one_passage(self, claim, passage):

        prompt = f"""
You are a strict academic fact-checking system.

Compare ONE factual claim with ONE research passage.

CLAIM:
{claim}

RESEARCH PASSAGE:
{passage}

Choose exactly ONE label:

SUPPORTS
CONTRADICTS
IRRELEVANT
UNCLEAR

CLASSIFICATION RULES:

1. SUPPORTS:
The passage explicitly states the same fact as the claim.

2. CONTRADICTS:
The passage explicitly states the opposite of the claim.

3. IRRELEVANT:
The passage discusses a different subject and provides
no meaningful evidence about the claim.

4. UNCLEAR:
The passage discusses a related subject but does not
establish whether the claim is true or false.

IMPORTANT:

- If the passage explicitly states the claim, choose SUPPORTS.
- Never label a passage CONTRADICTS merely because it
  discusses another method or performance result.
- Performance is not the same as computational cost.
- Do not infer that a method is computationally efficient
  merely because it performs well.
- Do not invent information.
- Evaluate only the supplied passage.
- A passage that supports a claim must never be labelled
  CONTRADICTS.
- Use an exact quotation copied from the passage.
- If no relevant quotation exists, write NONE.

EXAMPLE:

Claim:
Method A is the least computationally expensive method.

Passage:
Method A is the least computationally expensive method
among the evaluated approaches.

Correct label:
SUPPORTS

Reason:
The passage explicitly states the same fact as the claim.

Return exactly this format:

LABEL: one_label_only
QUOTE: exact quotation or NONE
REASON: one short explanation
"""

        return self.llm.generate(prompt).strip()

    @staticmethod
    def parse_response(response):

        label_match = re.search(
            r"(?im)^LABEL:\s*(SUPPORTS|CONTRADICTS|IRRELEVANT|UNCLEAR)\s*$",
            response
        )

        quote_match = re.search(
            r"(?im)^QUOTE:\s*(.*)$",
            response
        )

        reason_match = re.search(
            r"(?im)^REASON:\s*(.*)$",
            response
        )

        if not label_match:
            return {
                "label": "UNCLEAR",
                "quote": "NONE",
                "reason": "Invalid model classification."
            }

        return {
            "label": label_match.group(1).upper(),
            "quote": (
                quote_match.group(1).strip()
                if quote_match else "NONE"
            ),
            "reason": (
                reason_match.group(1).strip()
                if reason_match else
                "No valid explanation returned."
            )
        }

    def validate_quote(self, quote, passage):

        if not quote or quote.upper() == "NONE":
            return False

        clean_quote = quote.strip("\"'“”‘’")

        if len(clean_quote) < 35:
            return False

        if len(clean_quote.split()) < 6:
            return False

        return (
            self.normalize_text(clean_quote)
            in self.normalize_text(passage)
        )

    def analyze_evidence(self, claim, evidence):

        if not evidence:
            return {
                "claim": claim,
                "evidence_results": [],
                "summary": {
                    "supports": 0,
                    "contradicts": 0,
                    "irrelevant": 0,
                    "unclear": 0
                },
                "status": "INSUFFICIENT EVIDENCE"
            }

        final_results = []

        for i, item in enumerate(evidence, start=1):

            evidence_id = f"E{i}"
            passage = item.get("text", "")

            if not passage.strip():
                final_results.append({
                    "evidence_id": evidence_id,
                    "label": "UNCLEAR",
                    "quote": "NONE",
                    "reason": "Retrieved passage is empty.",
                    "source": item.get("source", "UNKNOWN"),
                    "page": item.get("page", "UNKNOWN")
                })
                continue

            try:
                response = self.analyze_one_passage(
                    claim,
                    passage
                )

                print("\n========== RAW LLM RESPONSE ==========")
                print(response)
                print("========== END RAW RESPONSE ==========\n")

                parsed = self.parse_response(response)

                label = parsed["label"]
                quote = parsed["quote"]
                reason = parsed["reason"]

                quote_valid = self.validate_quote(
                    quote,
                    passage
                )

                if label in ("SUPPORTS", "CONTRADICTS"):

                    if not quote_valid:
                        label = "UNCLEAR"
                        quote = "NONE"
                        reason = (
                            "Classification rejected because "
                            "the quotation is missing, too short, "
                            "or does not match the original passage."
                        )

                elif quote.upper() != "NONE" and not quote_valid:

                    label = "UNCLEAR"
                    quote = "NONE"
                    reason = (
                        "Quotation rejected because it is too short "
                        "or does not match the original passage."
                    )

                else:
                    quote = (
                        quote.strip("\"'“”‘’")
                        if quote_valid else "NONE"
                    )

            except Exception as error:

                label = "UNCLEAR"
                quote = "NONE"
                reason = (
                    f"Evidence analysis failed: "
                    f"{type(error).__name__}"
                )

            final_results.append({
                "evidence_id": evidence_id,
                "label": label,
                "quote": quote,
                "reason": reason,
                "source": item.get("source", "UNKNOWN"),
                "page": item.get("page", "UNKNOWN")
            })

        summary = {
            "supports": 0,
            "contradicts": 0,
            "irrelevant": 0,
            "unclear": 0
        }

        for result in final_results:
            key = result["label"].lower()
            summary[key] += 1

        return {
            "claim": claim,
            "evidence_results": final_results,
            "summary": summary,
            "status": "ANALYSIS COMPLETED"
        }

    @staticmethod
    def format_results(results):

        output = []

        output.append(f"CLAIM: {results['claim']}")
        output.append("")

        for item in results["evidence_results"]:

            output.append(
                f"{item['evidence_id']}: {item['label']}"
            )
            output.append(f"QUOTE: {item['quote']}")
            output.append(f"REASON: {item['reason']}")
            output.append(f"SOURCE: {item['source']}")
            output.append(f"PAGE: {item['page']}")
            output.append("")

        output.append("EVIDENCE SUMMARY:")

        for label, count in results["summary"].items():
            output.append(f"{label.upper()}: {count}")

        output.append(f"STATUS: {results['status']}")

        return "\n".join(output)
