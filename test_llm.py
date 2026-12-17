from core.llm_client import LocalLLM

llm = LocalLLM()

answer = llm.generate(
    "Explain hallucination detection in large language models."
)

print("\nMODEL RESPONSE:\n")
print(answer)
