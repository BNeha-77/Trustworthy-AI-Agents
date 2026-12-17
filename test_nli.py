
import numpy as np
from sentence_transformers import CrossEncoder

MODEL_NAME = "cross-encoder/nli-deberta-v3-small"

print("Loading DeBERTa NLI model on CPU...")

model = CrossEncoder(
    MODEL_NAME,
    device="cpu",
    max_length=256
)

print("Model loaded successfully.")

print("Model labels:", model.model.config.id2label)

labels = ["CONTRADICTS", "SUPPORTS", "UNCLEAR"]

claim = (
    "Using more samples increases the computational "
    "costs of sample-based SelfCheckGPT methods."
)

tests = [
    {
        "name": "Original academic passage",
        "premise": (
            "Although sample-based methods are expected "
            "to perform better when more samples are drawn, "
            "this has higher computational costs."
        ),
        "expected": "SUPPORTS"
    },
    {
        "name": "Explicit paraphrase",
        "premise": (
            "Drawing a larger number of samples for "
            "sample-based SelfCheckGPT methods increases "
            "their computational cost."
        ),
        "expected": "SUPPORTS"
    },
    {
        "name": "Direct statement",
        "premise": (
            "More samples lead to higher computational costs."
        ),
        "expected": "SUPPORTS"
    },
    {
        "name": "Unrelated passage",
        "premise": (
            "SelfCheckGPT with unigram (max) works well "
            "across different setups."
        ),
        "expected": "UNCLEAR"
    },
    {
        "name": "Direct contradiction",
        "premise": (
            "Using more samples reduces the computational "
            "costs of sample-based SelfCheckGPT methods."
        ),
        "expected": "CONTRADICTS"
    }
]

pairs = [
    (test["premise"], claim)
    for test in tests
]

scores = np.asarray(
    model.predict(
        pairs,
        batch_size=5,
        show_progress_bar=False
    )
)

probabilities = np.exp(
    scores - np.max(scores, axis=1, keepdims=True)
)

probabilities /= probabilities.sum(axis=1, keepdims=True)

correct = 0

for i, test in enumerate(tests):

    index = int(np.argmax(probabilities[i]))
    predicted = labels[index]

    confidence = float(probabilities[i][index])

    passed = predicted == test["expected"]

    if passed:
        correct += 1

    print("\n" + "=" * 55)
    print("TEST:", test["name"])
    print("EXPECTED:", test["expected"])
    print("PREDICTED:", predicted)
    print("CONFIDENCE:", round(confidence, 4))
    print("RESULT:", "PASS" if passed else "CHECK")

    for j, label in enumerate(labels):
        print(
            f"{label}: "
            f"{probabilities[i][j]:.4f}"
        )

print("\n" + "=" * 55)
print(f"ACCURACY: {correct}/{len(tests)}")
print("DEBERTA TESTING COMPLETED")
