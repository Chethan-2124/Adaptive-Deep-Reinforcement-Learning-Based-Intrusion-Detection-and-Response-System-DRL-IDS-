"""Comprehensive unit and integration tests for DRL-IDS."""

import sys
from pathlib import Path
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from auth import AuthManager
from baseline_model import BaselineDetector
from data_loader import DataLoader
from database import DatabaseManager
from dqn_agent import DQNAgent
from evaluator import ModelEvaluator
from feature_selector import FeatureSelector
from pipeline import DRLIDSPipeline
from preprocessor import DataPreprocessor
from response_manager import ResponseManager
from rl_env import IntrusionDetectionEnv
from threat_assessor import ThreatAssessor


def test_auth_and_db(tmp_path):
    db = DatabaseManager(str(tmp_path / "test.db"))
    auth = AuthManager(db)
    admin = auth.authenticate("admin", "admin123")
    assert admin is not None
    assert auth.is_authorized(admin, "admin") is True
    assert auth.authenticate("admin", "wrong") is None


def test_data_loader_and_preprocessor():
    df = DataLoader.generate_sample_dataset(n_samples=300, random_state=42)
    loader = DataLoader(label_col="label")
    report = loader.validate_dataset(df)
    assert report["num_records"] == 300

    prep = DataPreprocessor(label_col="label", binary_classification=True)
    splits = prep.fit_transform_split(df)
    assert splits["X_train"].shape[0] > 0
    assert splits["X_test"].shape[0] > 0
    assert not np.isnan(splits["X_train"]).any()


def test_feature_selector_and_baseline():
    df = DataLoader.generate_sample_dataset(n_samples=300, random_state=42)
    prep = DataPreprocessor(label_col="label", binary_classification=True)
    splits = prep.fit_transform_split(df)

    fs = FeatureSelector(variance_threshold=0.0)
    X_train = fs.fit_transform(splits["X_train"], splits["feature_names"])
    X_test = fs.transform(splits["X_test"])

    baseline = BaselineDetector(n_estimators=20, max_depth=10)
    baseline.train(X_train, splits["y_train"])
    preds, confs = baseline.predict(X_test)
    metrics = ModelEvaluator.evaluate(splits["y_test"], preds)
    assert metrics["accuracy"] > 0.7


def test_dqn_agent_and_env():
    X = np.random.rand(100, 10).astype(np.float32)
    y = np.random.randint(0, 2, size=100)
    env = IntrusionDetectionEnv(X, y)
    agent = DQNAgent(state_dim=10, action_dim=2, batch_size=16)
    history = agent.train(env, episodes=50)
    assert len(history["rewards"]) == 50
    preds, confs = agent.predict(X[:10])
    assert len(preds) == 10


def test_threat_assessor_and_response(tmp_path):
    db = DatabaseManager(str(tmp_path / "resp.db"))
    assessor = ThreatAssessor()
    responder = ResponseManager(db)

    assessment = assessor.assess(predicted_label=1, confidence=0.92, class_name="DoS")
    assert assessment["severity"] == "Critical"
    res = responder.handle_event(assessment, source_identifier="10.0.0.5")
    assert res["alert_id"] is not None
    assert res["action_id"] is not None


def test_full_pipeline_end_to_end(tmp_path):
    pipeline = DRLIDSPipeline(
        db_path=str(tmp_path / "e2e.db"),
        artifacts_dir=str(tmp_path / "artifacts"),
    )
    summary = pipeline.run(n_synthetic=400, dqn_episodes=200, log_sample_events=10)
    assert summary["baseline_metrics"]["accuracy"] > 0.7
    assert "f1_score" in summary["dqn_metrics"]
