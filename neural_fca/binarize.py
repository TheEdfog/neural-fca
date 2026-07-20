from __future__ import annotations

import numpy as np
import pandas as pd


class QuantileBinarizer:
    """Turn numeric columns into named boolean threshold attributes."""

    def __init__(self, quantiles: tuple[float, ...] = (0.33, 0.67)) -> None:
        if not quantiles or any(not 0 < value < 1 for value in quantiles):
            raise ValueError("quantiles must be between zero and one")
        self.quantiles = tuple(sorted(set(quantiles)))
        self.thresholds_: dict[str, tuple[float, ...]] = {}

    def fit(self, frame: pd.DataFrame) -> QuantileBinarizer:
        numeric = frame.select_dtypes(include="number")
        if numeric.empty:
            raise ValueError("at least one numeric column is required")
        self.thresholds_ = {}
        for column in numeric:
            values = numeric[column].quantile(self.quantiles)
            self.thresholds_[column] = tuple(dict.fromkeys(float(value) for value in values))
        return self

    def transform(self, frame: pd.DataFrame) -> pd.DataFrame:
        if not self.thresholds_:
            raise RuntimeError("fit must be called before transform")
        result: dict[str, np.ndarray] = {}
        for column, thresholds in self.thresholds_.items():
            if column not in frame:
                raise ValueError(f"missing column: {column}")
            values = pd.to_numeric(frame[column], errors="raise").to_numpy()
            for threshold in thresholds:
                result[f"{column} > {threshold:.6g}"] = values > threshold
        return pd.DataFrame(result, index=frame.index, dtype=bool)

    def fit_transform(self, frame: pd.DataFrame) -> pd.DataFrame:
        return self.fit(frame).transform(frame)
