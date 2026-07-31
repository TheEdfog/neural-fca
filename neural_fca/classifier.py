from __future__ import annotations

import numpy as np
import pandas as pd

from neural_fca.concepts import FormalConcept, concept_activations, mine_concepts


class NeuralFCAClassifier:
    """A concept-neuron layer with a trainable logistic output."""

    def __init__(
        self,
        *,
        max_concepts: int = 24,
        min_support: int = 8,
        max_order: int = 2,
        learning_rate: float = 0.2,
        epochs: int = 800,
        l2: float = 0.01,
        decision_threshold: float = 0.5,
    ) -> None:
        if learning_rate <= 0:
            raise ValueError("learning_rate must be positive")
        if epochs <= 0:
            raise ValueError("epochs must be positive")
        if l2 < 0:
            raise ValueError("l2 must not be negative")
        if not 0 < decision_threshold < 1:
            raise ValueError("decision_threshold must be between zero and one")
        self.max_concepts = max_concepts
        self.min_support = min_support
        self.max_order = max_order
        self.learning_rate = learning_rate
        self.epochs = epochs
        self.l2 = l2
        self.decision_threshold = decision_threshold
        self.concepts_: list[FormalConcept] = []
        self.weights_: np.ndarray | None = None

    def fit(self, context: pd.DataFrame, target: pd.Series | np.ndarray) -> NeuralFCAClassifier:
        labels = np.asarray(target, dtype=float)
        self.concepts_ = mine_concepts(
            context,
            labels,
            max_concepts=self.max_concepts,
            min_support=self.min_support,
            max_order=self.max_order,
        )
        if not self.concepts_:
            raise ValueError("no concepts meet the support threshold")
        hidden = concept_activations(context, self.concepts_)
        design = np.column_stack([np.ones(len(hidden)), hidden])
        weights = np.zeros(design.shape[1], dtype=float)

        for _ in range(self.epochs):
            probabilities = _sigmoid(design @ weights)
            gradient = design.T @ (probabilities - labels) / len(labels)
            gradient[1:] += self.l2 * weights[1:]
            weights -= self.learning_rate * gradient

        self.weights_ = weights
        return self

    def predict_proba(self, context: pd.DataFrame) -> np.ndarray:
        self._check_fitted()
        hidden = concept_activations(context, self.concepts_)
        design = np.column_stack([np.ones(len(hidden)), hidden])
        positive = _sigmoid(design @ self.weights_)
        return np.column_stack([1 - positive, positive])

    def predict(self, context: pd.DataFrame) -> np.ndarray:
        return (self.predict_proba(context)[:, 1] >= self.decision_threshold).astype(int)

    def explain(self, row: pd.Series, *, top_k: int = 5) -> list[dict[str, object]]:
        self._check_fitted()
        one_row = pd.DataFrame([row], columns=row.index)
        active = concept_activations(one_row, self.concepts_)[0]
        contributions = active * self.weights_[1:]
        ranked = np.argsort(np.abs(contributions))[::-1]
        result = []
        for index in ranked:
            if active[index] == 0:
                continue
            concept = self.concepts_[index]
            result.append(
                {
                    "intent": concept.intent,
                    "contribution": float(contributions[index]),
                    "support": concept.support,
                    "positive_rate": concept.positive_rate,
                }
            )
            if len(result) == top_k:
                break
        return result

    def _check_fitted(self) -> None:
        if self.weights_ is None or not self.concepts_:
            raise RuntimeError("fit must be called before prediction")


def _sigmoid(values: np.ndarray) -> np.ndarray:
    clipped = np.clip(values, -35, 35)
    return 1 / (1 + np.exp(-clipped))
