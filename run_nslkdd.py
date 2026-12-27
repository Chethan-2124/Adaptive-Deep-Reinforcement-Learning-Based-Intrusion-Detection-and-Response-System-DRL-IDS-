"""Run DRL-IDS on the real NSL-KDD dataset downloaded via kagglehub."""

from pathlib import Path
import kagglehub
import pandas as pd

from pipeline import DRLIDSPipeline

NSL_KDD_COLUMNS = [
    "duration", "protocol_type", "service", "flag", "src_bytes", "dst_bytes",
    "land", "wrong_fragment", "urgent", "hot", "num_failed_logins", "logged_in",
    "num_compromised", "root_shell", "su_attempted", "num_root", "num_file_creations",
    "num_shells", "num_access_files", "num_outbound_cmds", "is_host_login",
    "is_guest_login", "count", "srv_count", "serror_rate", "srv_serror_rate",
    "rerror_rate", "srv_rerror_rate", "same_srv_rate", "diff_srv_rate",
    "srv_diff_host_rate", "dst_host_count", "dst_host_srv_count",
    "dst_host_same_srv_rate", "dst_host_diff_srv_rate",
    "dst_host_same_src_port_rate", "dst_host_srv_diff_host_rate",
    "dst_host_serror_rate", "dst_host_srv_serror_rate",
    "dst_host_rerror_rate", "dst_host_srv_rerror_rate",
    "label", "difficulty_level",
]


def main() -> None:
    cached_dir = Path.home() / ".cache" / "kagglehub" / "datasets" / "hassan06" / "nslkdd" / "versions" / "1"
    dataset_dir = cached_dir if cached_dir.exists() else Path(kagglehub.dataset_download("hassan06/nslkdd"))
    train_txt = dataset_dir / "KDDTrain+.txt"

    df = pd.read_csv(train_txt, names=NSL_KDD_COLUMNS)
    df = df.drop(columns=["difficulty_level"])

    csv_path = Path("artifacts") / "nslkdd_train.csv"
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(csv_path, index=False)
    print(f"Prepared NSL-KDD CSV: {csv_path} ({len(df)} records)")

    pipeline = DRLIDSPipeline(db_path="drl_ids.db", artifacts_dir="artifacts")
    summary = pipeline.run(
        dataset_path=str(csv_path),
        dqn_episodes=2000,
        binary_classification=True,
        log_sample_events=30,
    )

    print("\n=== Real NSL-KDD Results ===")
    print("Selected Features:", summary["selected_features"])
    print("Baseline RF Metrics:", summary["baseline_metrics"])
    print("DQN Agent Metrics:  ", summary["dqn_metrics"])
    print("DQN Avg Reward (last 100):", summary["dqn_avg_reward_last_100"])


if __name__ == "__main__":
    main()
