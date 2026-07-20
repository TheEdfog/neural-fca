from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class FormalConcept:
    intent: tuple[str, ...]
    support: int
    positive_rate: float
    score: float


def _validate_context(context: pd.DataFrame, target: pd.Series | np.ndarray) -> np.ndarray:
    if context.empty:
        raise ValueError("context must not be empty")
    values = context.to_numpy()
    if not np.isin(values, [False, True, 0, 1]).all():
        raise ValueError("context must contain binary values")
    labels = np.asarray(target, dtype=int)
    if len(labels) != len(context):
        raise ValueError("context and target must have the same length")
    if set(np.unique(labels)) - {0, 1}:
        raise ValueError("target must be binary")
    return labels


def mine_concepts(
    context: pd.DataFrame,
    target: pd.Series | np.ndarray,
    *,
    max_concepts: int = 24,
    min_support: int = 8,
    max_order: int = 2,
) -> list[FormalConcept]:
    """Select useful single-attribute and conjunctive formal concepts."""
    labels = _validate_context(context, target)
    if max_concepts <= 0:
        raise ValueError("max_concepts must be positive")
    if min_support <= 0:
        raise ValueError("min_support must be positive")
    if max_order not in {1, 2, 3}:
        raise ValueError("max_order must be 1, 2 or 3")

    base_rate = float(labels.mean())
    columns = list(context.columns)
    candidates: list[FormalConcept] = []
    for order in range(1, max_order + 1):
        for intent in combinations(columns, order):
            extent = context.loc[:, list(intent)].all(axis=1).to_numpy()
            support = int(extent.sum())
            if support < min_support or support == len(context):
                continue
            positive_rate = float(labels[extent].mean())
            separation = abs(positive_rate - base_rate)
            score = separation * float(np.sqrt(support / len(context)))
            candidates.append(FormalConcept(intent, support, positive_rate, score))

    candidates.sort(key=lambda item: (item.score, item.support, -len(item.intent)), reverse=True)
    return candidates[:max_concepts]


def concept_activations(context: pd.DataFrame, concepts: list[FormalConcept]) -> np.ndarray:
    if not concepts:
        raise ValueError("at least one concept is required")
    columns = set(context.columns)
    matrix = []
    for concept in concepts:
        missing = set(concept.intent) - columns
        if missing:
            raise ValueError(f"context is missing concept attributes: {sorted(missing)}")
        matrix.append(context.loc[:, list(concept.intent)].all(axis=1).to_numpy(dtype=float))
    return np.column_stack(matrix)
