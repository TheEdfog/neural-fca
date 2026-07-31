import numpy as np
import pandas as pd
import pytest

from neural_fca import NeuralFCAClassifier, QuantileBinarizer, mine_concepts


def sample_context() -> tuple[pd.DataFrame, pd.Series]:
    rng = np.random.default_rng(42)
    frame = pd.DataFrame(
        {
            "income": rng.normal(50, 12, 240),
            "recency": rng.uniform(0, 100, 240),
            "web_visits": rng.poisson(4, 240),
        }
    )
    target = ((frame["income"] > 52) & (frame["recency"] < 55)).astype(int)
    return frame, target


def test_binarizer_uses_training_thresholds():
    frame, _ = sample_context()
    binarizer = QuantileBinarizer().fit(frame.iloc[:180])
    train = binarizer.transform(frame.iloc[:180])
    test = binarizer.transform(frame.iloc[180:])
    assert list(train.columns) == list(test.columns)
    assert all(dtype.kind == "b" for dtype in train.dtypes)


def test_binarizer_does_not_repeat_thresholds_for_constant_columns():
    frame = pd.DataFrame({"constant": [1.0] * 10})
    context = QuantileBinarizer().fit_transform(frame)
    assert context.shape == (10, 1)


def test_concept_mining_returns_interpretable_intents():
    frame, target = sample_context()
    context = QuantileBinarizer().fit_transform(frame)
    concepts = mine_concepts(context, target, max_concepts=10, min_support=10)
    assert 0 < len(concepts) <= 10
    assert all(concept.intent for concept in concepts)
    assert all(concept.support >= 10 for concept in concepts)
    for concept in concepts:
        extent = context.loc[:, list(concept.intent)].all(axis=1)
        closure = tuple(column for column in context.columns if context.loc[extent, column].all())
        assert concept.intent == closure


def test_classifier_fits_and_explains():
    frame, target = sample_context()
    context = QuantileBinarizer().fit_transform(frame)
    classifier = NeuralFCAClassifier(max_concepts=20, min_support=10, epochs=1_000)
    classifier.fit(context, target)
    predictions = classifier.predict(context)
    assert (predictions == target.to_numpy()).mean() > 0.8
    explanation = classifier.explain(context.iloc[0])
    assert explanation
    assert {"intent", "contribution", "support", "positive_rate"} <= explanation[0].keys()


def test_classifier_rejects_invalid_training_settings():
    with np.testing.assert_raises(ValueError):
        NeuralFCAClassifier(epochs=0)


@pytest.mark.parametrize("threshold", [0.0, 1.0, -0.1, 1.1])
def test_classifier_rejects_invalid_decision_threshold(threshold: float) -> None:
    with pytest.raises(ValueError, match="decision_threshold"):
        NeuralFCAClassifier(decision_threshold=threshold)


def test_classifier_uses_configured_decision_threshold(monkeypatch) -> None:
    classifier = NeuralFCAClassifier(decision_threshold=0.7)
    probabilities = np.array([[0.4, 0.6], [0.2, 0.8]])
    monkeypatch.setattr(classifier, "predict_proba", lambda context: probabilities)

    predictions = classifier.predict(pd.DataFrame(index=range(2)))

    np.testing.assert_array_equal(predictions, np.array([0, 1]))


def test_fractional_target_is_not_silently_coerced() -> None:
    context = pd.DataFrame({"a": [True, False], "b": [False, True]})
    with pytest.raises(ValueError, match="binary"):
        mine_concepts(context, np.array([0.5, 1.0]), min_support=1)
