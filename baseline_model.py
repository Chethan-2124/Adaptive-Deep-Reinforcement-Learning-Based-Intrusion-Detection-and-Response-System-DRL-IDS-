"""Module 5: Machine Learning Baseline Detection."""

import pickle
from pathlib import Path
from typing import Any, Dict, Optional, Tuple
import numpy as np
from sklearn.ensemble import RandomForestClassifier


class BaselineDetector:
    """Random Forest baseline classifier for intrusion detection."""

    def __init__(self, n_estimators: int = 100, max_depth: Optional[int] = 20, random_state: int = 42) -> None:
        self.model = RandomForestClassifier(
            n_estimators=n_estimators,
            max_depth=max_depth,
            random_state=random_state,
            n_jobs=-1,
        )
        self.is_trained = False

    def train(self, X_train: np.ndarray, y_train: np.ndarray) -> None:
        self.model.fit(X_train, y_train)
        self.is_trained = True

    def predict(self, X: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        if not self.is_trained:
            raise RuntimeError("BaselineDetector must be trained before calling predict().")
        preds = self.model.predict(X)
        probs = self.model.predict_proba(X)
        confidences = probs.max(axis=1)
        return preds, confidences

    def save(self, path: str) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump(self.model, f)

    def load(self, path: str) -> None:
        with open(path, "rb") as f:
            self.model = pickle.load(f)
        self.is_trained = True
