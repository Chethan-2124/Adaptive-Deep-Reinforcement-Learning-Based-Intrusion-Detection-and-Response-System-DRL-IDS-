"""Module 4: Feature Extraction and Selection."""

from typing import List, Optional
import numpy as np
from sklearn.feature_selection import VarianceThreshold


class FeatureSelector:
    """Selects consistent, non-redundant features using training data only."""

    def __init__(self, variance_threshold: float = 0.0) -> None:
        self.variance_threshold = variance_threshold
        self.selector = VarianceThreshold(threshold=variance_threshold)
        self.selected_indices: Optional[np.ndarray] = None
        self.selected_feature_names: List[str] = []

    def fit_transform(self, X_train: np.ndarray, feature_names: List[str]) -> np.ndarray:
        X_selected = self.selector.fit_transform(X_train)
        mask = self.selector.get_support()
        self.selected_indices = np.where(mask)[0]
        self.selected_feature_names = [feature_names[i] for i in self.selected_indices]
        return X_selected.astype(np.float32)

    def transform(self, X: np.ndarray) -> np.ndarray:
        if self.selected_indices is None:
            raise RuntimeError("FeatureSelector has not been fitted yet.")
        if X.shape[1] < int(self.selected_indices.max()) + 1:
            raise ValueError(
                f"Input feature count {X.shape[1]} does not match expected schema."
            )
        return self.selector.transform(X).astype(np.float32)
