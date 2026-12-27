"""End-to-end DRL-IDS Pipeline Orchestrator."""

from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional

from baseline_model import BaselineDetector
from data_loader import DataLoader
from database import DatabaseManager
from dqn_agent import DQNAgent
from evaluator import ModelEvaluator
from feature_selector import FeatureSelector
from preprocessor import DataPreprocessor
from response_manager import ResponseManager
from rl_env import IntrusionDetectionEnv
from threat_assessor import ThreatAssessor


class DRLIDSPipeline:
    """Coordinates dataset loading, preprocessing, baseline & DQN training, evaluation, and alerting."""

    def __init__(self, db_path: str = "drl_ids.db", artifacts_dir: str = "artifacts") -> None:
        self.db = DatabaseManager(db_path=db_path)
        self.artifacts_dir = Path(artifacts_dir)
        self.artifacts_dir.mkdir(parents=True, exist_ok=True)
        self.loader = DataLoader(label_col="label")
        self.assessor = ThreatAssessor()
        self.responder = ResponseManager(self.db)

    def run(
        self,
        dataset_path: Optional[str] = None,
        n_synthetic: int = 2000,
        dqn_episodes: int = 1200,
        binary_classification: bool = True,
        log_sample_events: int = 25,
    ) -> Dict[str, Any]:
        # 1. Load or generate dataset
        if dataset_path:
            df, data_report = self.loader.load_csv(dataset_path)
        else:
            sample_csv = self.artifacts_dir / "sample_nsl_kdd.csv"
            df = self.loader.generate_sample_dataset(n_samples=n_synthetic, save_path=str(sample_csv))
            data_report = self.loader.validate_dataset(df)

        # 2. Preprocess (fit on train only)
        preprocessor = DataPreprocessor(
            label_col="label",
            binary_classification=binary_classification,
            scaler_type="minmax",
        )
        splits = preprocessor.fit_transform_split(df)

        # 3. Feature Selection
        selector = FeatureSelector(variance_threshold=0.0)
        X_train = selector.fit_transform(splits["X_train"], splits["feature_names"])
        X_test = selector.transform(splits["X_test"])
        y_train = splits["y_train"]
        y_test = splits["y_test"]

        # 4. Baseline ML Model
        baseline = BaselineDetector(n_estimators=100, max_depth=20)
        baseline.train(X_train, y_train)
        baseline.save(str(self.artifacts_dir / "baseline_rf.pkl"))

        base_preds, base_confs, base_lat = ModelEvaluator.measure_inference(baseline.predict, X_test)
        base_metrics = ModelEvaluator.evaluate(y_test, base_preds, latency_ms=base_lat)

        # 5. DQN Agent
        env = IntrusionDetectionEnv(X_train, y_train)
        dqn = DQNAgent(
            state_dim=env.state_dim,
            action_dim=env.action_dim,
            epsilon_decay_steps=max(200, int(dqn_episodes * 0.7)),
        )
        history = dqn.train(env, episodes=dqn_episodes)
        dqn.save(str(self.artifacts_dir / "dqn_model.pt"))

        dqn_preds, dqn_confs, dqn_lat = ModelEvaluator.measure_inference(dqn.predict, X_test)
        dqn_metrics = ModelEvaluator.evaluate(y_test, dqn_preds, latency_ms=dqn_lat)

        # 6. Save Evaluation Results & Training History
        now_iso = datetime.now(timezone.utc).isoformat()
        self.db.save_evaluation_result("Random Forest (Baseline)", base_metrics, now_iso)
        self.db.save_evaluation_result("Deep Q-Network (DQN Agent)", dqn_metrics, now_iso)

        import json, pickle
        # Save training reward/loss history (downsampled to ~100 points for charting)
        step = max(1, len(history["rewards"]) // 100)
        hist_payload = {
            "episodes": list(range(1, len(history["rewards"]) + 1, step)),
            "rewards": [round(float(r), 4) for r in history["rewards"][::step]],
            "losses": [round(float(l), 4) for l in history["losses"][::step]],
        }
        (self.artifacts_dir / "training_history.json").write_text(json.dumps(hist_payload))
        with open(self.artifacts_dir / "preprocessor.pkl", "wb") as f:
            pickle.dump({"preprocessor": preprocessor, "selector": selector}, f)

        # 7. Threat Assessment & Alert Generation on sample test records
        inv_map = preprocessor.inverse_class_mapping
        for idx in range(min(log_sample_events, len(X_test))):
            pred_label = int(dqn_preds[idx])
            conf = float(dqn_confs[idx])
            class_name = inv_map.get(pred_label, "unknown")
            assessment = self.assessor.assess(
                predicted_label=pred_label,
                confidence=conf,
                class_name=class_name,
                model_version="dqn_v1",
            )
            self.responder.handle_event(
                assessment=assessment,
                source_identifier=f"192.168.1.{(idx % 250) + 1}",
                destination_identifier="10.0.0.10",
            )

        return {
            "data_report": data_report,
            "selected_features": len(selector.selected_feature_names),
            "baseline_metrics": base_metrics,
            "dqn_metrics": dqn_metrics,
            "dqn_avg_reward_last_100": round(float(sum(history["rewards"][-100:]) / max(1, len(history["rewards"][-100:]))), 4),
        }


if __name__ == "__main__":
    pipeline = DRLIDSPipeline()
    summary = pipeline.run()
    print("=== DRL-IDS Pipeline Run Complete ===")
    print("Baseline RF Metrics:", summary["baseline_metrics"])
    print("DQN Agent Metrics:  ", summary["dqn_metrics"])
    print("DQN Avg Reward (last 100):", summary["dqn_avg_reward_last_100"])
