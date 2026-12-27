"""Module 7: Threat Classification and Risk Assessment."""

from datetime import datetime, timezone
from typing import Any, Dict


class ThreatAssessor:
    """Maps model predictions and confidence scores to threat categories, risk scores, and severities."""

    def assess(
        self,
        predicted_label: int,
        confidence: float,
        class_name: str = "unknown",
        model_version: str = "dqn_v1",
    ) -> Dict[str, Any]:
        confidence = float(max(0.0, min(1.0, confidence)))
        timestamp = datetime.now(timezone.utc).isoformat()

        if predicted_label == 0 or class_name.lower() == "normal":
            threat_category = "Normal"
            risk_score = round((1.0 - confidence) * 20.0, 2)
            severity = "Low"
        else:
            threat_category = "Malicious" if confidence >= 0.70 else "Suspicious"
            risk_score = round(40.0 + confidence * 60.0, 2)
            if risk_score >= 85.0:
                severity = "Critical"
            elif risk_score >= 70.0:
                severity = "High"
            elif risk_score >= 45.0:
                severity = "Medium"
            else:
                severity = "Low"

        return {
            "timestamp": timestamp,
            "predicted_class": class_name,
            "threat_category": threat_category,
            "risk_score": risk_score,
            "severity": severity,
            "confidence": round(confidence, 4),
            "model_version": model_version,
        }
