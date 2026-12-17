
from core.llm_client import LocalLLM


class ClaimVerificationAgent:

    ALLOWED_STATUSES = {
        "SUPPORTED",
        "CONTRADICTED",
        "INSUFFICIENT EVIDENCE"
    }

    def __init__(self):
        self.llm = LocalLLM()

    def verify_claim(self, claim, evidence, analysis_results):

        # No retrieved evidence means the claim cannot be verified.
        if not evidence:
            return {
                "claim": claim,
                "status": "INSUFFICIENT EVIDENCE",
                "reason": "No research evidence was retrieved.",
                "supporting_evidence": [],
                "contradicting_evidence": [],
                "sources": []
            }

        if not analysis_results:
            return {
                "claim": claim,
                "status": "INSUFFICIENT EVIDENCE",
                "reason": "Evidence analysis results are missing.",
                "supporting_evidence": [],
                "contradicting_evidence": [],
                "sources": []
            }

        evidence_results = analysis_results.get(
            "evidence_results", []
        )

        if not evidence_results:
            return {
                "claim": claim,
                "status": "INSUFFICIENT EVIDENCE",
                "reason": "No evidence passages were successfully analysed.",
                "supporting_evidence": [],
                "contradicting_evidence": [],
                "sources": []
            }

        # Prepare the original passages for final verification.
        original_evidence = {}

        for i, item in enumerate(evidence, start=1):

            original_evidence[f"E{i}"] = item

        evidence_text = ""

        supporting_evidence = []
        contradicting_evidence = []
        sources = []

        for result in evidence_results:

            evidence_id = result.get("evidence_id", "")
            label = result.get("label", "UNCLEAR")
            quote = result.get("quote", "NONE")
            reason = result.get("reason", "")

            original_item = original_evidence.get(evidence_id)

            if original_item is None:
                continue

            source = original_item.get("source", "UNKNOWN")
            page = original_item.get("page", "UNKNOWN")
            passage = original_item.get("text", "")

            evidence_text += (
                f"\n{evidence_id}:\n"
                f"Analysis label: {label}\n"
                f"Analysis reason: {reason}\n"
                f"Extracted quotation: {quote}\n"
                f"Source: {source}\n"
                f"Page: {page}\n"
                f"Original research passage:\n{passage[:1500]}\n"
            )

            if label == "SUPPORTS":
                supporting_evidence.append(evidence_id)

            elif label == "CONTRADICTS":
                contradicting_evidence.append(evidence_id)

            sources.append({
                "evidence_id": evidence_id,
                "source": source,
                "page": page,
                "label": label
            })

        if not evidence_text.strip():
            return {
                "claim": claim,
                "status": "INSUFFICIENT EVIDENCE",
                "reason": "No matching original evidence was available.",
                "supporting_evidence": [],
                "contradicting_evidence": [],
                "sources": []
            }

        prompt = f"""
You are a strict academic claim verification system.

Your task is to make ONE final decision about whether a factual
claim is supported by the ORIGINAL research passages.

CLAIM:
{claim}

EVIDENCE ANALYSIS RESULTS AND ORIGINAL PASSAGES:
{evidence_text}

Choose exactly ONE final status:

SUPPORTED:
Use only when the original research passages directly establish
the complete claim.

CONTRADICTED:
Use only when the original research passages directly establish
that the claim is false or establish its opposite.

INSUFFICIENT EVIDENCE:
Use when the available passages are missing, indirect, ambiguous,
incomplete, irrelevant, or do not establish either conclusion.

STRICT VERIFICATION RULES:

1. Base your decision on the original research passages.
2. Treat evidence-analysis labels as preliminary assessments,
   not as unquestionable facts.
3. Check whether each quoted statement genuinely supports
   or contradicts the claim.
4. Do not use external knowledge.
5. Do not invent facts, quotations, sources, or page numbers.
6. Do not interpret missing evidence as contradiction.
7. Do not generalize findings about one method or variant
   to all methods or variants.
8. Do not confuse performance improvements with reduced
   computational cost.
9. A claim must be supported in its complete scope.
10. If evidence supports only part of a compound claim,
    use INSUFFICIENT EVIDENCE.
11. If credible passages directly support and contradict
    the claim, use INSUFFICIENT EVIDENCE and explain the conflict.
12. Do not treat several passages from the same source as
    independent research sources.
13. Do not select SUPPORTED or CONTRADICTED merely because
    an earlier agent assigned that label.

Return exactly this format:

STATUS: SUPPORTED / CONTRADICTED / INSUFFICIENT EVIDENCE

REASON: One concise explanation based on the original passages.

EVIDENCE: Relevant evidence IDs, or NONE.
"""

        try:

            response = self.llm.generate(prompt).strip()

            status = self.extract_status(response)

            if status not in self.ALLOWED_STATUSES:
                return {
                    "claim": claim,
                    "status": "INSUFFICIENT EVIDENCE",
                    "reason": "The model returned an invalid verification status.",
                    "supporting_evidence": supporting_evidence,
                    "contradicting_evidence": contradicting_evidence,
                    "sources": sources,
                    "raw_response": response
                }

            reason = self.extract_field(response, "REASON")
            evidence_ids = self.extract_field(response, "EVIDENCE")

            return {
                "claim": claim,
                "status": status,
                "reason": reason,
                "evidence_ids": evidence_ids,
                "supporting_evidence": supporting_evidence,
                "contradicting_evidence": contradicting_evidence,
                "sources": sources
            }

        except Exception as error:

            return {
                "claim": claim,
                "status": "INSUFFICIENT EVIDENCE",
                "reason": (
                    f"Verification failed: {type(error).__name__}"
                ),
                "supporting_evidence": supporting_evidence,
                "contradicting_evidence": contradicting_evidence,
                "sources": sources
            }

    @staticmethod
    def extract_status(response):

        for line in response.splitlines():

            if line.strip().upper().startswith("STATUS:"):

                return line.split(":", 1)[1].strip().upper()

        return None

    @staticmethod
    def extract_field(response, field_name):

        prefix = f"{field_name}:"

        for line in response.splitlines():

            if line.strip().upper().startswith(prefix):

                return line.split(":", 1)[1].strip()

        return "NONE"

    @staticmethod
    def format_result(result):

        output = [
            f"CLAIM: {result['claim']}",
            f"STATUS: {result['status']}",
            f"REASON: {result['reason']}",
            "",
            "SUPPORTING EVIDENCE:",
            ", ".join(result.get("supporting_evidence", [])) or "NONE",
            "",
            "CONTRADICTING EVIDENCE:",
            ", ".join(result.get("contradicting_evidence", [])) or "NONE",
            "",
            "SOURCES:"
        ]

        for source in result.get("sources", []):

            output.append(
                f"{source['evidence_id']} - "
                f"{source['source']} - "
                f"Page {source['page']} - "
                f"{source['label']}"
            )

        return "\n".join(output)
