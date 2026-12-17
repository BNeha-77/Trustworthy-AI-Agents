
from core.llm_client import LocalLLM


class GenerationAgent:

    def __init__(self):
        self.llm = LocalLLM()

    def generate_answer(self, question, evidence):

        evidence_text = ""

        for i, item in enumerate(evidence, start=1):

            evidence_text += (
                f"\nEvidence {i}:\n"
                f"Source: {item['source']}\n"
                f"Page: {item['page']}\n"
                f"Content: {item['text']}\n"
            )

        prompt = f"""
You are an academic research assistant.

Answer the user's question using ONLY the evidence
provided below.

Rules:
1. Do not invent facts.
2. Do not use outside knowledge.
3. If evidence is insufficient, say so.
4. Cite the source filename and page number.
5. Distinguish direct evidence from interpretation.

Research Question:
{question}

Retrieved Evidence:
{evidence_text}

Provide your answer with supporting citations.
"""

        answer = self.llm.generate(prompt)

        return answer
