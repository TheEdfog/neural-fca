from __future__ import annotations

import json

from sklearn.datasets import load_breast_cancer
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split

from neural_fca.binarize import QuantileBinarizer
from neural_fca.classifier import NeuralFCAClassifier


def run_demo() -> dict[str, object]:
    dataset = load_breast_cancer(as_frame=True)
    x_train, x_test, y_train, y_test = train_test_split(
        dataset.data,
        dataset.target,
        test_size=0.25,
        random_state=42,
        stratify=dataset.target,
    )
    binarizer = QuantileBinarizer()
    train_context = binarizer.fit_transform(x_train)
    test_context = binarizer.transform(x_test)

    classifier = NeuralFCAClassifier(max_concepts=30, min_support=12, epochs=1_000)
    classifier.fit(train_context, y_train)
    predictions = classifier.predict(test_context)
    example_explanation = next(
        (
            explanation
            for _, row in test_context.iterrows()
            if (explanation := classifier.explain(row, top_k=3))
        ),
        [],
    )
    return {
        "accuracy": round(float(accuracy_score(y_test, predictions)), 4),
        "f1": round(float(f1_score(y_test, predictions)), 4),
        "concepts": len(classifier.concepts_),
        "example_explanation": example_explanation,
    }


def print_demo() -> None:
    print(json.dumps(run_demo(), indent=2))
