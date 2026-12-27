"""Module 2: Network Traffic Dataset Collection."""

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
import pandas as pd


class DataLoader:
    """Loads, validates, and summarizes network traffic datasets."""

    REQUIRED_MIN_COLUMNS = 2

    def __init__(self, label_col: str = "label") -> None:
        self.label_col = label_col

    def load_csv(self, file_path: str) -> Tuple[pd.DataFrame, Dict[str, Any]]:
        path = Path(file_path)
        if not path.exists() or not path.is_file():
            raise FileNotFoundError(f"Dataset file not found: {file_path}")

        df = pd.read_csv(path)
        report = self.validate_dataset(df)
        return df, report

    def validate_dataset(self, df: pd.DataFrame) -> Dict[str, Any]:
        if df.empty:
            raise ValueError("Loaded dataset is empty.")
        if df.shape[1] < self.REQUIRED_MIN_COLUMNS:
            raise ValueError(
                f"Dataset must have at least {self.REQUIRED_MIN_COLUMNS} columns, got {df.shape[1]}."
            )
        if self.label_col not in df.columns:
            raise ValueError(f"Required label column '{self.label_col}' not found in dataset.")

        missing_counts = df.isna().sum().to_dict()
        total_missing = int(sum(missing_counts.values()))
        duplicate_count = int(df.duplicated().sum())
        dtypes = {col: str(dtype) for col, dtype in df.dtypes.items()}
        class_distribution = df[self.label_col].value_counts(dropna=False).to_dict()

        return {
            "num_records": int(df.shape[0]),
            "num_columns": int(df.shape[1]),
            "label_column": self.label_col,
            "total_missing": total_missing,
            "duplicate_records": duplicate_count,
            "dtypes": dtypes,
            "class_distribution": {str(k): int(v) for k, v in class_distribution.items()},
        }

    @staticmethod
    def generate_sample_dataset(
        n_samples: int = 2000,
        random_state: int = 42,
        save_path: Optional[str] = None,
    ) -> pd.DataFrame:
        """Generates a realistic synthetic NSL-KDD-style network traffic dataset."""
        rng = np.random.default_rng(random_state)

        protocols = rng.choice(["tcp", "udp", "icmp"], size=n_samples, p=[0.7, 0.2, 0.1])
        services = rng.choice(["http", "ftp", "ssh", "dns", "smtp", "other"], size=n_samples)
        flags = rng.choice(["SF", "S0", "REJ", "RSTR"], size=n_samples, p=[0.6, 0.2, 0.1, 0.1])

        # Labels: ~60% normal, ~20% DoS, ~10% Probe, ~10% R2L/Exploit
        labels = rng.choice(
            ["normal", "DoS", "Probe", "R2L"],
            size=n_samples,
            p=[0.60, 0.20, 0.10, 0.10],
        )

        duration = np.where(labels == "normal", rng.exponential(5.0, n_samples), rng.exponential(1.2, n_samples))
        src_bytes = np.where(
            labels == "DoS",
            rng.integers(5000, 50000, n_samples),
            rng.integers(40, 4000, n_samples),
        )
        dst_bytes = np.where(
            labels == "normal",
            rng.integers(100, 8000, n_samples),
            rng.integers(0, 500, n_samples),
        )
        count = np.where(
            labels == "DoS",
            rng.integers(100, 511, n_samples),
            rng.integers(1, 50, n_samples),
        )
        srv_count = np.where(
            labels == "Probe",
            rng.integers(50, 300, n_samples),
            rng.integers(1, 40, n_samples),
        )
        serror_rate = np.where(
            labels == "DoS",
            rng.uniform(0.6, 1.0, n_samples),
            rng.uniform(0.0, 0.15, n_samples),
        )
        rerror_rate = np.where(
            labels == "Probe",
            rng.uniform(0.5, 1.0, n_samples),
            rng.uniform(0.0, 0.1, n_samples),
        )
        same_srv_rate = np.where(
            labels == "normal",
            rng.uniform(0.7, 1.0, n_samples),
            rng.uniform(0.05, 0.5, n_samples),
        )
        dst_host_count = rng.integers(1, 255, n_samples)
        dst_host_srv_count = np.where(
            labels == "R2L",
            rng.integers(1, 20, n_samples),
            rng.integers(20, 255, n_samples),
        )
        logged_in = np.where(labels == "normal", rng.choice([0, 1], n_samples, p=[0.2, 0.8]), rng.choice([0, 1], n_samples, p=[0.85, 0.15]))

        df = pd.DataFrame(
            {
                "duration": np.round(duration, 3),
                "protocol_type": protocols,
                "service": services,
                "flag": flags,
                "src_bytes": src_bytes,
                "dst_bytes": dst_bytes,
                "logged_in": logged_in,
                "count": count,
                "srv_count": srv_count,
                "serror_rate": np.round(serror_rate, 4),
                "rerror_rate": np.round(rerror_rate, 4),
                "same_srv_rate": np.round(same_srv_rate, 4),
                "dst_host_count": dst_host_count,
                "dst_host_srv_count": dst_host_srv_count,
                "label": labels,
            }
        )

        if save_path:
            Path(save_path).parent.mkdir(parents=True, exist_ok=True)
            df.to_csv(save_path, index=False)

        return df
