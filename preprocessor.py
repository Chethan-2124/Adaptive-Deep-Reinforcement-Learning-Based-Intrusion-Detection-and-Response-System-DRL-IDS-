"""Module 3: Data Preprocessing (Leakage-Free)."""

from typing import Any, Dict, List, Optional, Tuple
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder, StandardScaler


class DataPreprocessor:
    """Cleans, encodes, scales, and splits network traffic data without test leakage."""

    def __init__(
        self,
        label_col: str = "label",
        binary_classification: bool = True,
        scaler_type: str = "minmax",
        random_state: int = 42,
    ) -> None:
        self.label_col = label_col
        self.binary_classification = binary_classification
        self.scaler_type = scaler_type
        self.random_state = random_state
        self.transformer: Optional[ColumnTransformer] = None
        self.feature_names: List[str] = []
        self.class_mapping: Dict[str, int] = {}
        self.inverse_class_mapping: Dict[int, str] = {}

    def clean_data(self, df: pd.DataFrame) -> pd.DataFrame:
        cleaned = df.drop_duplicates().copy()
        cleaned.replace([np.inf, -np.inf], np.nan, inplace=True)
        return cleaned

    def encode_labels(self, y: pd.Series) -> np.ndarray:
        if self.binary_classification:
            self.class_mapping = {"normal": 0, "attack": 1}
            self.inverse_class_mapping = {0: "normal", 1: "attack"}
            return np.where(y.astype(str).str.lower() == "normal", 0, 1)

        unique_labels = sorted(y.astype(str).unique())
        self.class_mapping = {lbl: idx for idx, lbl in enumerate(unique_labels)}
        self.inverse_class_mapping = {idx: lbl for lbl, idx in self.class_mapping.items()}
        return y.astype(str).map(self.class_mapping).to_numpy()

    def fit_transform_split(
        self,
        df: pd.DataFrame,
        test_size: float = 0.2,
        val_size: float = 0.1,
    ) -> Dict[str, Any]:
        cleaned = self.clean_data(df)
        X = cleaned.drop(columns=[self.label_col])
        y_raw = cleaned[self.label_col]
        y = self.encode_labels(y_raw)

        X_train_val, X_test, y_train_val, y_test = train_test_split(
            X, y, test_size=test_size, stratify=y, random_state=self.random_state
        )

        relative_val = val_size / (1.0 - test_size)
        X_train, X_val, y_train, y_val = train_test_split(
            X_train_val,
            y_train_val,
            test_size=relative_val,
            stratify=y_train_val,
            random_state=self.random_state,
        )

        num_cols = X_train.select_dtypes(include=[np.number]).columns.tolist()
        cat_cols = X_train.select_dtypes(exclude=[np.number]).columns.tolist()

        scaler = MinMaxScaler() if self.scaler_type == "minmax" else StandardScaler()

        num_pipeline = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", scaler),
            ]
        )
        cat_pipeline = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
            ]
        )

        self.transformer = ColumnTransformer(
            transformers=[
                ("num", num_pipeline, num_cols),
                ("cat", cat_pipeline, cat_cols),
            ],
            remainder="drop",
        )

        X_train_t = self.transformer.fit_transform(X_train)
        X_val_t = self.transformer.transform(X_val)
        X_test_t = self.transformer.transform(X_test)

        self.feature_names = list(self.transformer.get_feature_names_out())

        return {
            "X_train": X_train_t.astype(np.float32),
            "X_val": X_val_t.astype(np.float32),
            "X_test": X_test_t.astype(np.float32),
            "y_train": y_train.astype(np.int64),
            "y_val": y_val.astype(np.int64),
            "y_test": y_test.astype(np.int64),
            "feature_names": self.feature_names,
            "class_mapping": self.class_mapping,
        }

    def transform_inference(self, df: pd.DataFrame) -> np.ndarray:
        if self.transformer is None:
            raise RuntimeError("Preprocessor has not been fitted yet.")
        cleaned = df.copy()
        if self.label_col in cleaned.columns:
            cleaned = cleaned.drop(columns=[self.label_col])
        cleaned.replace([np.inf, -np.inf], np.nan, inplace=True)
        return self.transformer.transform(cleaned).astype(np.float32)
