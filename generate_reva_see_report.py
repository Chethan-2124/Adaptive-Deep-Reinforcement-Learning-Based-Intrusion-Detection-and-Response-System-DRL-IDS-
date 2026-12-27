"""Generate REVA University Major Project Phase-1 SEE Report (.docx) matching the uploaded template."""

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor


def set_cell_bg(cell, hex_color: str) -> None:
    tcPr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:fill"), hex_color)
    shd.set(qn("w:val"), "clear")
    tcPr.append(shd)


def add_heading_styled(doc: Document, text: str, level: int = 1) -> None:
    p = doc.add_heading(text, level=level)
    r = p.runs[0]
    r.font.name = "Times New Roman"
    r.bold = True
    if level == 1:
        r.font.size = Pt(16)
        r.font.color.rgb = RGBColor(0x1F, 0x38, 0x64)
    elif level == 2:
        r.font.size = Pt(14)
    else:
        r.font.size = Pt(12)
    p.paragraph_format.space_before = Pt(10)
    p.paragraph_format.space_after = Pt(4)


def add_p(doc: Document, text: str, bold: bool = False, italic: bool = False, align=WD_ALIGN_PARAGRAPH.JUSTIFY) -> None:
    p = doc.add_paragraph()
    p.alignment = align
    r = p.add_run(text)
    r.font.name = "Times New Roman"
    r.font.size = Pt(12)
    r.bold = bold
    r.italic = italic
    p.paragraph_format.line_spacing = 1.5
    p.paragraph_format.space_after = Pt(6)


def add_table(doc: Document, headers: list, rows: list, col_widths=None) -> None:
    tbl = doc.add_table(rows=len(rows) + 1, cols=len(headers))
    tbl.style = "Table Grid"
    for i, h in enumerate(headers):
        c = tbl.rows[0].cells[i]
        c.text = ""
        r = c.paragraphs[0].add_run(h)
        r.font.name = "Times New Roman"
        r.font.size = Pt(10)
        r.bold = True
        r.font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF)
        set_cell_bg(c, "1F3864")
    for ri, row in enumerate(rows, 1):
        for ci, val in enumerate(row):
            c = tbl.rows[ri].cells[ci]
            c.text = ""
            r = c.paragraphs[0].add_run(str(val))
            r.font.name = "Times New Roman"
            r.font.size = Pt(10)
    if col_widths:
        for row in tbl.rows:
            for idx, w in enumerate(col_widths):
                row.cells[idx].width = Cm(w)
    doc.add_paragraph()


def main() -> None:
    doc = Document()
    for s in doc.sections:
        s.page_width = Cm(21.0)
        s.page_height = Cm(29.7)
        s.top_margin = Cm(2.5)
        s.bottom_margin = Cm(2.5)
        s.left_margin = Cm(2.5)
        s.right_margin = Cm(2.5)

    # ── PAGE 1: REVA UNIVERSITY COVER / FORM ──────────────────────────────
    add_p(doc, "REVA UNIVERSITY", bold=True, align=WD_ALIGN_PARAGRAPH.CENTER)
    add_p(doc, "Bengaluru, India\nSchool of Computer Science and Engineering", bold=True, align=WD_ALIGN_PARAGRAPH.CENTER)
    add_p(doc, "MAJOR PROJECT PHASE 1 SEE", bold=True, align=WD_ALIGN_PARAGRAPH.CENTER)

    add_table(
        doc,
        ["Field", "Details"],
        [
            ["Course Code", "[Insert Course Code]"],
            ["Academic Year / Semester", "2025–2026 / 7th Semester"],
            ["Program", "B.Tech in Computer Science and Engineering"],
            ["Project Title", "Adaptive Deep Reinforcement Learning-Based Intrusion Detection and Response System (DRL-IDS)"],
            ["Type of Project", "Research & Software Development (Cybersecurity / AI-ML)"],
            ["Guide Name & Designation", "[Guide Name, Designation – Verify]"],
            ["Student Details (SRN / Name / Sec / Mobile / Email)", "[SRN, Full Name, Sec, Mobile, Email – Verify]"],
        ],
        col_widths=[6.0, 10.0],
    )
    doc.add_page_break()

    # ── PAGE 2: DECLARATION ───────────────────────────────────────────────
    add_heading_styled(doc, "Declaration", level=1)
    add_p(
        doc,
        'We hereby declare that the Major Project Report entitled "Adaptive Deep Reinforcement Learning-Based '
        'Intrusion Detection and Response System (DRL-IDS)" is an original record of the work carried out by us '
        'under the guidance and supervision of our designated project guide, as part of the academic requirements '
        'for the completion of our degree.',
    )
    add_p(
        doc,
        "We affirm that the work presented in this report is our own, and that all information, ideas, data, "
        "figures, and materials obtained from external sources have been appropriately acknowledged and cited "
        "wherever applicable. We further declare that this report, either in whole or in part, has not been "
        "copied, reproduced, or submitted elsewhere for the award of any other degree, diploma, or academic "
        "qualification without due acknowledgement.",
    )
    add_p(doc, "\n<Sign>\nName of the Student: [Verify]\nSRN: [Verify]", align=WD_ALIGN_PARAGRAPH.LEFT)
    add_p(doc, "\nSignature of the Guide with date                    Signature of the HoD/Director with date", italic=True)
    doc.add_page_break()

    # ── PAGE 3: ABSTRACT & CONTENTS ───────────────────────────────────────
    add_heading_styled(doc, "Abstract", level=1)
    add_p(
        doc,
        "Conventional signature-based and static anomaly-based Intrusion Detection Systems (IDS) struggle to "
        "adapt to evolving cyber threats and often suffer from high false-positive rates. This project presents "
        "the Adaptive Deep Reinforcement Learning-Based Intrusion Detection and Response System (DRL-IDS), a "
        "modular framework that combines a supervised Random Forest baseline classifier with a Deep Q-Network "
        "(DQN) reinforcement learning agent. Using the NSL-KDD benchmark dataset (125,973 records), the system "
        "performs leakage-free preprocessing, variance-based feature selection (120 features), and trains both "
        "models for comparative evaluation. Experimental results demonstrate 99.77% accuracy (F1: 0.9975) for "
        "the Random Forest baseline and 98.44% accuracy (F1: 0.9833, latency: 0.0011 ms/sample) for the DQN "
        "agent. In Phase 1, all 10 core modules, SQLite persistence, and a Flask SOC monitoring dashboard with "
        "live inference and response-action approval were implemented and verified (6/6 automated tests passing). "
        "Phase 2 will extend the system with Double/Dueling DQN, Explainable AI (SHAP), and live packet capture.",
    )
    doc.add_page_break()

    # ── CHAPTER 1: INTRODUCTION ───────────────────────────────────────────
    add_heading_styled(doc, "Part A – Major Project Report (Phase-1)", level=1)
    add_heading_styled(doc, "Chapter 1: Introduction", level=1)

    add_heading_styled(doc, "1.1 Background and Motivation", level=2)
    add_p(
        doc,
        "The rapid growth of cloud services, IoT devices, and enterprise networks has expanded the attack surface "
        "for cyber adversaries. Traditional signature-based IDS tools (e.g., Snort, Suricata) rely on known "
        "attack signatures and fail against zero-day exploits. Deep Reinforcement Learning (DRL) frames intrusion "
        "detection as a sequential decision-making problem where an agent learns optimal classification and "
        "response policies through reward feedback.",
    )

    add_heading_styled(doc, "1.2 Problem Statement", level=2)
    add_p(
        doc,
        "There is a need for an adaptive, end-to-end intrusion detection and response system that can accurately "
        "classify network traffic, minimize false-negative and false-positive rates through asymmetric reward "
        "shaping, and present actionable security alerts in an interactive SOC dashboard.",
    )

    add_heading_styled(doc, "1.3 Objectives", level=2)
    for obj in [
        "1. Design a leakage-free preprocessing and feature selection pipeline for benchmark datasets (NSL-KDD).",
        "2. Implement a Random Forest baseline classifier and a PyTorch Deep Q-Network (DQN) RL agent.",
        "3. Evaluate both models using Accuracy, Precision, Recall, F1-Score, FPR, and inference latency.",
        "4. Build a Threat Assessment, Response Management, and Flask SOC Monitoring Dashboard.",
    ]:
        add_p(doc, obj)

    add_heading_styled(doc, "1.4 Scope and Limitations", level=2)
    add_p(
        doc,
        "Phase 1 operates on offline public datasets (NSL-KDD) and simulated response actions (Log, Monitor, "
        "Rate Limit, Block IP). Live packet capture and automated firewall enforcement are scoped for Phase 2.",
    )

    add_heading_styled(doc, "1.5 Module and Team Contribution", level=2)
    add_table(
        doc,
        ["Module", "Description", "Owner", "Phase"],
        [
            ["M1–M4", "Authentication, Data Loader, Leakage-Free Preprocessor, Feature Selector", "[Member 1]", "Phase-1 (Done)"],
            ["M5–M6", "Random Forest Baseline & PyTorch DQN RL Agent + Environment", "[Member 2]", "Phase-1 (Done)"],
            ["M7–M8", "Threat Assessor, Risk Scoring & Policy Response Manager", "[Member 3]", "Phase-1 (Done)"],
            ["M9–M10", "Flask SOC Dashboard (Charts, Live Tester) & Model Evaluator", "[Member 4]", "Phase-1 (Done)"],
            ["Extensions", "Double/Dueling DQN, SHAP Explainability, Live PCAP Capture", "Full Team", "Phase-2 (Planned)"],
        ],
        col_widths=[2.5, 7.5, 3.0, 3.0],
    )

    # ── CHAPTER 2: LITERATURE SURVEY & REQUIREMENT ANALYSIS ───────────────
    add_heading_styled(doc, "Chapter 2: Literature Survey and Requirement Analysis", level=1)
    add_heading_styled(doc, "2.1 Papers Surveyed", level=2)
    add_table(
        doc,
        ["Ref.", "Authors, Year", "Technique", "Strengths", "Limitations"],
        [
            ["[1]", "Kheddar et al., 2025", "RL/DQN-based IDS Survey", "Comprehensive RL-IDS taxonomy", "Evaluated on synthetic/balanced data"],
            ["[2]", "[Verify], [Year]", "MDP + RL CNF Placement", "Near-optimal latency reduction", "Simulation only; no security focus"],
            ["[3]", "[Verify], [Year]", "PPO Kubernetes Scheduler", "API-compatible RL environment", "No intrusion-aware scheduling"],
            ["[4]", "[Verify], [Year]", "Hybrid GNN for 6G", "Captures graph topology", "High compute cost"],
            ["[5]", "[Verify], [Year]", "RL Jamming Mitigation", "Adversarial reward shaping", "RF simulation gaps"],
        ],
        col_widths=[1.2, 3.2, 3.8, 3.9, 3.9],
    )
    add_heading_styled(doc, "2.2 Literature Gaps Identified", level=2)
    add_p(
        doc,
        "Most surveyed RL-IDS works focus solely on offline classification without integrating a supervised "
        "baseline comparison, risk-based response recommendation, or an interactive SOC monitoring dashboard.",
    )
    add_heading_styled(doc, "2.3–2.6 Requirements, Tech Stack & Dataset", level=2)
    add_p(
        doc,
        "Functional requirements cover authentication (FR-01), CSV loading/validation (FR-02/03), preprocessing "
        "(FR-04/05), baseline & DQN training (FR-06/07), threat assessment/response (FR-10–13), and dashboard/evaluation "
        "(FR-14–17). Tech Stack: Python 3.12, PyTorch, Scikit-learn, Pandas, NumPy, Flask, Chart.js, SQLite, Pytest. "
        "Dataset: Kaggle NSL-KDD (hassan06/nslkdd, KDDTrain+.txt, 125,973 records, 41 features + label).",
    )

    # ── CHAPTER 3 & 4: SYSTEM & DETAILED DESIGN ───────────────────────────
    add_heading_styled(doc, "Chapter 3 & 4: System Design and Detailed Design", level=1)
    add_p(
        doc,
        "The system follows a 6-layer modular architecture: Access (auth.py), Data (data_loader.py), "
        "Preparation (preprocessor.py, feature_selector.py), Detection (baseline_model.py, rl_env.py, dqn_agent.py), "
        "Assessment & Response (threat_assessor.py, response_manager.py), and Presentation/Persistence (app.py, database.py). "
        "SQLite tables include Users, DetectionEvents, SecurityAlerts, ResponseActions, and EvaluationResults. "
        "All implementation modules strictly align with the Phase-1 flowcharts, UML class/sequence diagrams, and DFDs.",
    )

    # ── CHAPTER 5: IMPLEMENTATION ─────────────────────────────────────────
    add_heading_styled(doc, "Chapter 5: Implementation", level=1)
    add_table(
        doc,
        ["Milestone", "Target", "Achieved", "Evidence"],
        [
            ["Core implementation (Data, Baseline, DQN)", "~30%", "100%", "data_loader.py, baseline_model.py, dqn_agent.py"],
            ["Complete and refine (Risk, Response, DB)", "~55%", "100%", "threat_assessor.py, response_manager.py, database.py"],
            ["Consolidation & Dashboard Integration", "~70%", "100%", "pipeline.py, app.py, templates/index.html"],
        ],
        col_widths=[6.0, 2.0, 2.0, 6.0],
    )

    # ── CHAPTER 6: TESTING ────────────────────────────────────────────────
    add_heading_styled(doc, "Chapter 6: Testing", level=1)
    add_table(
        doc,
        ["ID", "Type", "Input", "Expected", "Actual", "Pass / Fail"],
        [
            ["TC-01", "Unit", "admin / admin123", "Authenticated session", "Authenticated", "PASS"],
            ["TC-02", "Unit", "300 synthetic records", "Leakage-free split, no NaN", "No NaN, valid split", "PASS"],
            ["TC-03", "Functional", "Train Random Forest", "Accuracy > 0.70", "Accuracy > 0.70", "PASS"],
            ["TC-04", "Unit", "DQN 50 episodes", "50 rewards, 10 preds", "50 rewards, 10 preds", "PASS"],
            ["TC-05", "Functional", "Confidence 0.92 DoS", "Critical alert + action", "Critical alert logged", "PASS"],
            ["TC-06", "Integration", "Full end-to-end pipeline", "Metrics & DB populated", "6/6 pytest passed", "PASS"],
        ],
        col_widths=[1.5, 2.2, 3.5, 3.5, 3.5, 1.8],
    )

    # ── CHAPTER 7: RESULTS AND DISCUSSION ─────────────────────────────────
    add_heading_styled(doc, "Chapter 7: Results and Discussion", level=1)
    add_table(
        doc,
        ["Model", "Accuracy", "Precision", "Recall", "F1-Score", "FPR", "Latency (ms/sample)"],
        [
            ["Random Forest (Baseline)", "0.9977", "0.9986", "0.9964", "0.9975", "0.0012", "0.0060"],
            ["Deep Q-Network (DQN Agent)", "0.9844", "0.9801", "0.9864", "0.9833", "0.0174", "0.0011"],
        ],
        col_widths=[4.2, 2.0, 2.0, 2.0, 2.0, 1.8, 2.0],
    )
    add_p(
        doc,
        "On the real NSL-KDD dataset (125,973 records, 120 selected features), the Random Forest baseline achieved "
        "99.77% accuracy, while the DQN agent achieved 98.44% accuracy with 5.4x faster per-sample inference latency "
        "(0.0011 ms vs 0.0060 ms) and converged to an average reward of 1.0 over the final 100 training episodes.",
    )

    # ── CHAPTER 8: PHASE-1 STATUS AND PHASE-2 PLAN ────────────────────────
    add_heading_styled(doc, "Chapter 8: Phase-1 Status and Phase-2 Plan", level=1)
    add_p(doc, "Completion Status: 100% of Phase-1 core modules, testing, and SOC dashboard are complete.", bold=True)
    add_table(
        doc,
        ["Pending Item (Phase-2)", "Effort", "Planned Dates", "Risk and Mitigation"],
        [
            ["Double DQN & Dueling DQN", "2 weeks", "[Phase-2 Month 1]", "Training instability -> tune target sync"],
            ["Explainable AI (SHAP integration)", "2 weeks", "[Phase-2 Month 2]", "Compute overhead -> sample-based SHAP"],
            ["Live Packet Capture (Scapy/PyShark)", "3 weeks", "[Phase-2 Month 2–3]", "OS permissions -> isolated testbed"],
        ],
        col_widths=[4.5, 2.0, 3.5, 6.0],
    )

    # ── CHAPTER 9: CONCLUSION & REFERENCES ────────────────────────────────
    add_heading_styled(doc, "Chapter 9: Conclusion and Future Work", level=1)
    add_p(
        doc,
        "Phase 1 successfully delivered a working, tested, end-to-end DRL-IDS prototype with a Random Forest "
        "baseline, PyTorch DQN agent, SQLite persistence, and an interactive Flask SOC dashboard. Phase 2 will "
        "focus on Double/Dueling DQN, XAI explainability, and live network traffic integration.",
    )

    add_heading_styled(doc, "References", level=1)
    add_p(
        doc,
        '[1] H. Kheddar, D. W. Dawoud, A. I. Awad, Y. Himeur, and M. K. Khan, "Reinforcement-Learning-Based '
        'Intrusion Detection in Communication Networks: A Review," IEEE Communications Surveys & Tutorials, 2025.\n'
        '[2] V. Mnih et al., "Human-Level Control Through Deep Reinforcement Learning," Nature, vol. 518, pp. 529–533, 2015.\n'
        '[3] M. Tavallaee et al., "A Detailed Analysis of the KDD CUP 99 Data Set," Proc. IEEE CISDA, 2009.',
    )

    out_path = "REVA_Phase1_SEE_Report.docx"
    doc.save(out_path)
    print(f"Saved {out_path}")


if __name__ == "__main__":
    main()
