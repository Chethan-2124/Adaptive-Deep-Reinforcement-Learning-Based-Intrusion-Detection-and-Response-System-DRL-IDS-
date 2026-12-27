"""Module 8: Automated Response and Alert Management."""

from typing import Any, Dict, Optional
from database import DatabaseManager


class ResponseManager:
    """Generates alerts, recommends policy-based actions, and executes authorized responses."""

    ALLOWED_ACTIONS = {
        "Log Only",
        "Monitor",
        "Rate Limit",
        "Block Source IP (Simulated)",
        "Escalate to SOC",
    }

    def __init__(self, db: DatabaseManager) -> None:
        self.db = db

    def recommend_action(self, severity: str) -> str:
        mapping = {
            "Low": "Log Only",
            "Medium": "Monitor",
            "High": "Rate Limit",
            "Critical": "Block Source IP (Simulated)",
        }
        return mapping.get(severity, "Escalate to SOC")

    def handle_event(
        self,
        assessment: Dict[str, Any],
        source_identifier: Optional[str] = None,
        destination_identifier: Optional[str] = None,
    ) -> Dict[str, Any]:
        event_id = self.db.log_detection_event(
            timestamp=assessment["timestamp"],
            predicted_class=assessment["predicted_class"],
            model_version=assessment["model_version"],
            risk_score=assessment["risk_score"],
            source_identifier=source_identifier,
            destination_identifier=destination_identifier,
        )

        severity = assessment["severity"]
        alert_id = None
        action_id = None
        recommended = self.recommend_action(severity)

        if assessment["threat_category"] in {"Suspicious", "Malicious"}:
            alert_id = self.db.create_alert(event_id=event_id, severity=severity, status="Open")
            approval_status = "Approved" if severity in {"Low", "Medium"} else "Pending"
            execution_status = "Success (Simulated)" if approval_status == "Approved" else "Not executed"
            action_id = self.db.create_response_action(
                event_id=event_id,
                recommended_action=recommended,
                approval_status=approval_status,
                execution_status=execution_status,
            )

        return {
            "event_id": event_id,
            "alert_id": alert_id,
            "action_id": action_id,
            "recommended_action": recommended,
            "severity": severity,
        }

    def approve_and_execute(self, action_id: int, action_name: str, authorized: bool = False) -> Dict[str, Any]:
        if action_name not in self.ALLOWED_ACTIONS:
            raise ValueError(f"Action '{action_name}' is not in the allow-list.")
        if not authorized:
            self.db.update_response_action(action_id, "Rejected", "Not executed")
            return {"action_id": action_id, "status": "Rejected"}

        self.db.update_response_action(action_id, "Approved", "Success (Simulated)")
        return {"action_id": action_id, "status": "Success (Simulated)"}
