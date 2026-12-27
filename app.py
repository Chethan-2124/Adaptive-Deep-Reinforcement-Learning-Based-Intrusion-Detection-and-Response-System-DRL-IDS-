"""Module 9: Monitoring Dashboard and Reporting (Enhanced SOC UI/UX)."""

import csv
import io
import json
from pathlib import Path
from flask import Flask, Response, jsonify, redirect, render_template, request, session, url_for
from auth import AuthManager
from database import DatabaseManager
from pipeline import DRLIDSPipeline
from response_manager import ResponseManager

app = Flask(__name__)
app.secret_key = "drl-ids-dev-secret-key"

db = DatabaseManager("drl_ids.db")
auth_manager = AuthManager(db)
response_manager = ResponseManager(db)
pipeline = DRLIDSPipeline(db_path="drl_ids.db")

UPLOAD_DIR = Path("artifacts/uploads")
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)


@app.route("/login", methods=["GET", "POST"])
def login():
    error = None
    if request.method == "POST":
        username = request.form.get("username", "").strip()
        password = request.form.get("password", "")
        user = auth_manager.authenticate(username, password)
        if user:
            session["user"] = user
            return redirect(url_for("dashboard"))
        error = "Invalid username or password."
    return render_template("login.html", error=error)


@app.route("/logout")
def logout():
    session.pop("user", None)
    return redirect(url_for("login"))


@app.route("/")
def dashboard():
    user = session.get("user")
    if not user:
        return redirect(url_for("login"))
    events = db.get_recent_events(limit=30)
    alerts = db.get_recent_alerts(limit=30)
    actions = db.get_response_actions(limit=30)
    evaluations = db.get_evaluation_results(limit=2)
    nslkdd_exists = (Path("artifacts") / "nslkdd_train.csv").exists()
    hist_path = Path("artifacts") / "training_history.json"
    training_history = json.loads(hist_path.read_text()) if hist_path.exists() else {"episodes": [], "rewards": [], "losses": []}
    return render_template(
        "index.html",
        user=user,
        events=events,
        alerts=alerts,
        actions=actions,
        evaluations=evaluations,
        nslkdd_exists=nslkdd_exists,
        training_history=training_history,
    )


@app.route("/api/predict-sample", methods=["POST"])
def api_predict_sample():
    if not session.get("user"):
        return jsonify({"error": "Unauthorized"}), 401
    import pickle
    import pandas as pd
    from baseline_model import BaselineDetector
    from dqn_agent import DQNAgent
    from threat_assessor import ThreatAssessor

    prep_path = Path("artifacts") / "preprocessor.pkl"
    rf_path = Path("artifacts") / "baseline_rf.pkl"
    dqn_path = Path("artifacts") / "dqn_model.pt"
    if not (prep_path.exists() and rf_path.exists() and dqn_path.exists()):
        return jsonify({"error": "Models not trained yet. Run the pipeline first."}), 400

    data = request.get_json(silent=True) or {}
    row = {
        "duration": float(data.get("duration", 0)),
        "protocol_type": data.get("protocol_type", "tcp"),
        "service": data.get("service", "http"),
        "flag": data.get("flag", "SF"),
        "src_bytes": float(data.get("src_bytes", 200)),
        "dst_bytes": float(data.get("dst_bytes", 1500)),
        "logged_in": int(data.get("logged_in", 1)),
        "count": int(data.get("count", 5)),
        "srv_count": int(data.get("srv_count", 5)),
        "serror_rate": float(data.get("serror_rate", 0.0)),
        "rerror_rate": float(data.get("rerror_rate", 0.0)),
        "same_srv_rate": float(data.get("same_srv_rate", 1.0)),
        "dst_host_count": int(data.get("dst_host_count", 50)),
        "dst_host_srv_count": int(data.get("dst_host_srv_count", 50)),
    }
    df_row = pd.DataFrame([row])
    with open(prep_path, "rb") as f:
        bundle = pickle.load(f)
    prep = bundle["preprocessor"]
    selector = bundle["selector"]
    # Align missing columns with 0 if trained on full NSL-KDD
    for col in prep.transformer.feature_names_in_:
        if col not in df_row.columns:
            df_row[col] = 0
    X = selector.transform(prep.transform_inference(df_row))

    rf = BaselineDetector()
    rf.load(str(rf_path))
    rf_pred, rf_conf = rf.predict(X)

    dqn = DQNAgent(state_dim=X.shape[1], action_dim=len(prep.inverse_class_mapping))
    dqn.load(str(dqn_path))
    dqn_pred, dqn_conf = dqn.predict(X)

    inv = prep.inverse_class_mapping
    assessor = ThreatAssessor()
    dqn_assess = assessor.assess(int(dqn_pred[0]), float(dqn_conf[0]), inv.get(int(dqn_pred[0]), "unknown"), "dqn_v1")
    return jsonify({
        "baseline_class": inv.get(int(rf_pred[0]), "unknown"),
        "baseline_confidence": round(float(rf_conf[0]), 4),
        "dqn_class": dqn_assess["predicted_class"],
        "dqn_confidence": dqn_assess["confidence"],
        "risk_score": dqn_assess["risk_score"],
        "severity": dqn_assess["severity"],
        "recommended_action": response_manager.recommend_action(dqn_assess["severity"]),
    })


@app.route("/api/run-pipeline", methods=["POST"])
def api_run_pipeline():
    user = session.get("user")
    if not auth_manager.is_authorized(user, required_role="admin"):
        return jsonify({"error": "Unauthorized"}), 403

    dataset_choice = request.form.get("dataset_choice", "synthetic")
    dqn_episodes = int(request.form.get("dqn_episodes", 1200))
    binary_mode = request.form.get("binary_mode", "true").lower() == "true"

    dataset_path = None
    if dataset_choice == "nslkdd":
        candidate = Path("artifacts") / "nslkdd_train.csv"
        if candidate.exists():
            dataset_path = str(candidate)
    elif dataset_choice == "upload" and "csv_file" in request.files:
        f = request.files["csv_file"]
        if f and f.filename:
            save_path = UPLOAD_DIR / f.filename
            f.save(save_path)
            dataset_path = str(save_path)

    result = pipeline.run(
        dataset_path=dataset_path,
        n_synthetic=2000,
        dqn_episodes=dqn_episodes,
        binary_classification=binary_mode,
        log_sample_events=25,
    )
    return jsonify(result)


@app.route("/api/actions/<int:action_id>/approve", methods=["POST"])
def api_approve_action(action_id: int):
    user = session.get("user")
    if not auth_manager.is_authorized(user, required_role="admin"):
        return jsonify({"error": "Unauthorized"}), 403
    data = request.get_json(silent=True) or {}
    action_name = data.get("action_name", "Monitor")
    authorized = bool(data.get("authorized", True))
    res = response_manager.approve_and_execute(action_id, action_name, authorized=authorized)
    return jsonify(res)


@app.route("/api/alerts/<int:alert_id>/status", methods=["POST"])
def api_update_alert_status(alert_id: int):
    user = session.get("user")
    if not auth_manager.is_authorized(user, required_role="analyst"):
        return jsonify({"error": "Unauthorized"}), 403
    data = request.get_json(silent=True) or {}
    status = data.get("status", "Acknowledged")
    db.update_alert_status(alert_id, status)
    return jsonify({"alert_id": alert_id, "status": status})


@app.route("/api/export/alerts.csv")
def api_export_alerts():
    if not session.get("user"):
        return jsonify({"error": "Unauthorized"}), 401
    alerts = db.get_recent_alerts(limit=500)
    output = io.StringIO()
    writer = csv.writer(output)
    writer.writerow(["alert_id", "event_id", "timestamp", "source_identifier", "predicted_class", "risk_score", "severity", "status"])
    for a in alerts:
        writer.writerow([
            a["alert_id"], a["event_id"], a["timestamp"], a["source_identifier"],
            a["predicted_class"], a["risk_score"], a["severity"], a["status"]
        ])
    return Response(
        output.getvalue(),
        mimetype="text/csv",
        headers={"Content-Disposition": "attachment;filename=drl_ids_alerts.csv"},
    )


@app.route("/api/export/evaluations.json")
def api_export_evaluations():
    if not session.get("user"):
        return jsonify({"error": "Unauthorized"}), 401
    evals = db.get_evaluation_results(limit=20)
    return Response(
        json.dumps(evals, indent=2),
        mimetype="application/json",
        headers={"Content-Disposition": "attachment;filename=drl_ids_evaluations.json"},
    )


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)
