# Neural FCA

Neural FCA is a small classifier built around Formal Concept Analysis. Groups of binary attributes become hidden concept neurons, and a trainable output layer combines their activations. A prediction can be traced back to concepts such as `high income AND recent customer` instead of being represented only by an opaque score.

This project began as coursework for Ordered Sets in Data Analysis. The first version lived in a long Colab notebook and depended on Kaggle credentials, Google Drive paths and several research libraries. I rewrote the core in NumPy and pandas so the example can run locally without private files or specialised sparse tensor packages.

## How it works

Numeric columns are converted to boolean threshold attributes using quantiles fitted on the training set. The miner uses short conjunctions as generators, closes each generator against the binary context and removes duplicate intents. It then ranks the resulting formal concepts by support and class separation.

Each selected concept becomes a fixed hidden neuron. It activates when all attributes in its intent are present. A logistic output layer is trained with gradient descent. The model can then report which active concepts contributed most to an individual prediction.

## Run the example

```bash
python -m venv .venv
python -m pip install -e ".[dev]"
python -m neural_fca demo
```

The example uses the breast cancer dataset bundled with scikit-learn. It prints accuracy, F1, the number of selected concepts and one explanation. The built-in dataset keeps the example reproducible; the original marketing experiment is described in the notebook.

The verified demo result is accuracy `0.9301` and F1 `0.9462` with 30 selected concepts. The exact values are deterministic for the included split and settings.

## Use the classifier

```python
from neural_fca import NeuralFCAClassifier, QuantileBinarizer

binarizer = QuantileBinarizer()
train_context = binarizer.fit_transform(x_train)
test_context = binarizer.transform(x_test)

model = NeuralFCAClassifier(max_concepts=24, min_support=8)
model.fit(train_context, y_train)

predictions = model.predict(test_context)
explanation = model.explain(test_context.iloc[0])
```

## Checks

```bash
ruff check .
ruff format --check .
pytest
```

Tests cover training-only thresholds, concept support, classification and per-row explanations.

## Repository layout

```text
neural_fca/    binarisation, concept mining and classifier code
notebooks/     concise experiment by Alim Narmamatov
tests/         behaviour and explanation checks
```

## Limits

The miner starts from generators of at most three attributes and therefore does not enumerate the complete concept lattice. A closed intent may contain more attributes than its generator. This implementation is intended for study, small tabular datasets and explanation experiments, not as a drop-in replacement for specialised FCA libraries.
