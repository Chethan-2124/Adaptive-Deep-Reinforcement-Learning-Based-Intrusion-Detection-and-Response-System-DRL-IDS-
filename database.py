"""Database persistence layer for DRL-IDS (SQLite)."""

import json
import sqlite3
from pathlib import Path
from typing import Any, Dict, List, Optional


class DatabaseManager:
    """Manages SQLite persistence for users, events, alerts, actions, and evaluations."""

    def __init__(self, db_path: str = "drl_ids.db") -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path))
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON")
        return conn

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS Users (
                    user_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    username TEXT UNIQUE NOT NULL,
                    password_hash TEXT NOT NULL,
                    role TEXT NOT NULL DEFAULT 'analyst'
                );

                CREATE TABLE IF NOT EXISTS DetectionEvents (
                    event_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp TEXT NOT NULL,
                    source_identifier TEXT,
                    destination_identifier TEXT,
                    predicted_class TEXT NOT NULL,
                    risk_score REAL,
                    model_version TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS SecurityAlerts (
                    alert_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    event_id INTEGER NOT NULL,
                    severity TEXT NOT NULL,
                    status TEXT NOT NULL DEFAULT 'Open',
                    FOREIGN KEY (event_id) REFERENCES DetectionEvents(event_id)
                );

                CREATE TABLE IF NOT EXISTS ResponseActions (
                    action_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    event_id INTEGER NOT NULL,
                    recommended_action TEXT NOT NULL,
                    approval_status TEXT NOT NULL DEFAULT 'Pending',
                    execution_status TEXT NOT NULL DEFAULT 'Not executed',
                    FOREIGN KEY (event_id) REFERENCES DetectionEvents(event_id)
                );

                CREATE TABLE IF NOT EXISTS EvaluationResults (
                    evaluation_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    model_version TEXT NOT NULL,
                    metrics_json TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );
                """
            )

    # --- Users ---
    def create_user(self, username: str, password_hash: str, role: str = "analyst") -> int:
        with self._connect() as conn:
            cur = conn.execute(
                "INSERT INTO Users (username, password_hash, role) VALUES (?, ?, ?)",
                (username, password_hash, role),
            )
            return int(cur.lastrowid)

    def get_user(self, username: str) -> Optional[Dict[str, Any]]:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM Users WHERE username = ?", (username,)
            ).fetchone()
            return dict(row) if row else None

    # --- DetectionEvents ---
    def log_detection_event(
        self,
        timestamp: str,
        predicted_class: str,
        model_version: str,
        risk_score: Optional[float] = None,
        source_identifier: Optional[str] = None,
        destination_identifier: Optional[str] = None,
    ) -> int:
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO DetectionEvents
                (timestamp, source_identifier, destination_identifier, predicted_class, risk_score, model_version)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    timestamp,
                    source_identifier,
                    destination_identifier,
                    predicted_class,
                    risk_score,
                    model_version,
                ),
            )
            return int(cur.lastrowid)

    def get_recent_events(self, limit: int = 50) -> List[Dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM DetectionEvents ORDER BY event_id DESC LIMIT ?", (limit,)
            ).fetchall()
            return [dict(r) for r in rows]

    # --- SecurityAlerts ---
    def create_alert(self, event_id: int, severity: str, status: str = "Open") -> int:
        with self._connect() as conn:
            cur = conn.execute(
                "INSERT INTO SecurityAlerts (event_id, severity, status) VALUES (?, ?, ?)",
                (event_id, severity, status),
            )
            return int(cur.lastrowid)

    def get_recent_alerts(self, limit: int = 50) -> List[Dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT a.alert_id, a.event_id, a.severity, a.status,
                       e.timestamp, e.source_identifier, e.destination_identifier,
                       e.predicted_class, e.risk_score, e.model_version
                FROM SecurityAlerts a
                JOIN DetectionEvents e ON a.event_id = e.event_id
                ORDER BY a.alert_id DESC LIMIT ?
                """,
                (limit,),
            ).fetchall()
            return [dict(r) for r in rows]

    def update_alert_status(self, alert_id: int, status: str) -> None:
        with self._connect() as conn:
            conn.execute(
                "UPDATE SecurityAlerts SET status = ? WHERE alert_id = ?",
                (status, alert_id),
            )

    # --- ResponseActions ---
    def create_response_action(
        self,
        event_id: int,
        recommended_action: str,
        approval_status: str = "Pending",
        execution_status: str = "Not executed",
    ) -> int:
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO ResponseActions
                (event_id, recommended_action, approval_status, execution_status)
                VALUES (?, ?, ?, ?)
                """,
                (event_id, recommended_action, approval_status, execution_status),
            )
            return int(cur.lastrowid)

    def update_response_action(
        self, action_id: int, approval_status: str, execution_status: str
    ) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                UPDATE ResponseActions
                SET approval_status = ?, execution_status = ?
                WHERE action_id = ?
                """,
                (approval_status, execution_status, action_id),
            )

    def get_response_actions(self, limit: int = 50) -> List[Dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM ResponseActions ORDER BY action_id DESC LIMIT ?",
                (limit,),
            ).fetchall()
            return [dict(r) for r in rows]

    # --- EvaluationResults ---
    def save_evaluation_result(
        self, model_version: str, metrics: Dict[str, Any], created_at: str
    ) -> int:
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO EvaluationResults (model_version, metrics_json, created_at)
                VALUES (?, ?, ?)
                """,
                (model_version, json.dumps(metrics), created_at),
            )
            return int(cur.lastrowid)

    def get_evaluation_results(self, limit: int = 20) -> List[Dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM EvaluationResults ORDER BY evaluation_id DESC LIMIT ?",
                (limit,),
            ).fetchall()
            results = []
            for r in rows:
                item = dict(r)
                item["metrics"] = json.loads(item.pop("metrics_json"))
                results.append(item)
            return results
