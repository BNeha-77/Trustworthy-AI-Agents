
import numpy as np
from agents.nli_evidence_agent import NLIEvidenceAgent


def main():

    agent = NLIEvidenceAgent()

    print("\nMODEL LABEL MAPPING:")
    print(agent.model.model.config.id2label)

    test_pairs = [
        (
            "Although sample-based methods are expected to perform better "
            "when more samples are drawn, this has higher computational costs.",
            "Using more samples increases the computational costs of "
            "sample-based methods."
        ),
        (
            "Despite being the least computationally expensive method, "
            "SelfCheckGPT with unigram (max) works well across different setups.",
            "SelfCheckGPT with unigram (max) is the least computationally "
            "expensive method."
        ),
        (
            "The sky is blue.",
            "The sky has a blue color."
        ),
        (
            "The sky is blue.",
            "The sky is made of cheese."
        )
    ]

    print("\nRUNNING DIRECT NLI TESTS...")

    logits = np.asarray(
        agent.model.predict(
            test_pairs,
            show_progress_bar=False
        )
    )

    for i, scores in enumerate(logits):

        probabilities = np.exp(scores - np.max(scores))
        probabilities /= probabilities.sum()

        print("\n" + "=" * 55)
        print(f"TEST {i + 1}")
        print("PREMISE:", test_pairs[i][0])
        print("HYPOTHESIS:", test_pairs[i][1])
        print("RAW OUTPUT:", scores)
        print("SOFTMAX:", probabilities)
        print("PREDICTED CLASS:", np.argmax(probabilities))


if __name__ == "__main__":
    main()
