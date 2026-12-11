"""
AI-Based Network Intrusion Detection dashboard.

Passive detection only: this app classifies supplied/simulated traffic records.
It does not capture interfaces, block packets, or replace an operational IDS.
"""
from __future__ import annotations

import io
import random
import time
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from deep_translator import GoogleTranslator
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, precision_score, recall_score

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "ids_model.pkl"
SAMPLE_PATH = BASE_DIR / "sample_traffic.csv"
FEATURES = [
    "duration", "src_bytes", "dst_bytes", "wrong_fragment", "hot",
    "num_failed_logins", "logged_in", "count", "srv_count", "serror_rate",
]
CLASSES = ["Normal", "DoS Attack", "Probe / Scan", "Suspicious / Other"]
LANGUAGES = {
    "English": "en", "Urdu (اردو)": "ur", "Hindi (हिन्दी)": "hi",
    "Arabic (العربية)": "ar", "Spanish": "es", "French": "fr",
    "Chinese": "zh-CN", "German": "de", "Russian": "ru",
}
RTL_LANGUAGES = {"ur", "ar"}

st.set_page_config(
    page_title="AI Network IDS", page_icon="🛡️", layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_data(show_spinner=False, max_entries=2500)
def translate_text(text: str, target_code: str) -> str:
    """Translate a UI string once and cache it; English is the safe fallback."""
    if not text or target_code == "en":
        return text
    try:
        return GoogleTranslator(source="auto", target=target_code).translate(text) or text
    except Exception:
        return text


def t(text: str) -> str:
    return translate_text(text, st.session_state.get("language_code", "en"))


def inject_direction() -> None:
    rtl = st.session_state.get("language_code") in RTL_LANGUAGES
    direction = "rtl" if rtl else "ltr"
    align = "right" if rtl else "left"
    st.markdown(
        f"""
        <style>
        html, body, [data-testid="stAppViewContainer"] {{
            direction: {direction};
            text-align: {align};
        }}
        [data-testid="stSidebar"] {{ direction: {direction}; text-align: {align}; }}
        .alert-box {{
            border: 2px solid #d62728; background: rgba(214,39,40,.10);
            border-radius: 12px; padding: 16px; margin: 8px 0 16px 0;
        }}
        .normal-row {{ background-color: rgba(46, 160, 67, .12); }}
        .threat-row {{ background-color: rgba(214, 39, 40, .14); }}
        div[data-testid="stMetric"] {{
            border: 1px solid rgba(128,128,128,.25); padding: 12px;
            border-radius: 10px;
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def make_demo_data(rows: int = 240) -> pd.DataFrame:
    """Deterministic synthetic records for a safe, offline demonstration."""
    rng = np.random.default_rng(17)
    records = []
    for i in range(rows):
        label = CLASSES[i % len(CLASSES)]
        if label == "Normal":
            values = [rng.integers(0, 3), rng.integers(100, 5000),
                      rng.integers(100, 9000), 0, 0, 0, 1,
                      rng.integers(1, 40), rng.integers(1, 35),
                      rng.uniform(0, .08)]
        elif label == "DoS Attack":
            values = [0, rng.integers(0, 200), rng.integers(0, 500),
                      rng.integers(0, 2), 0, 0, 0,
                      rng.integers(150, 600), rng.integers(100, 500),
                      rng.uniform(.65, 1)]
        elif label == "Probe / Scan":
            values = [rng.integers(0, 5), rng.integers(0, 300),
                      rng.integers(0, 700), 0, 0, 0, 0,
                      rng.integers(50, 250), rng.integers(10, 120),
                      rng.uniform(.05, .55)]
        else:
            values = [rng.integers(0, 10), rng.integers(0, 1500),
                      rng.integers(0, 1500), 0, rng.integers(0, 4),
                      rng.integers(0, 3), rng.integers(0, 2),
                      rng.integers(10, 120), rng.integers(5, 90),
                      rng.uniform(.05, .75)]
        records.append(dict(zip(FEATURES, values)) | {"actual_label": label})
    return pd.DataFrame(records)


@st.cache_resource(show_spinner=False)
def load_detector():
    if MODEL_PATH.exists():
        artifact = joblib.load(MODEL_PATH)
        if isinstance(artifact, dict) and "model" in artifact:
            return artifact["model"], artifact.get("features", FEATURES), False
        return artifact, FEATURES, False
    # Zero-crash fallback: deterministic synthetic demo model.
    demo = make_demo_data(800)
    fallback = RandomForestClassifier(
        n_estimators=100, class_weight="balanced", random_state=17
    )
    fallback.fit(demo[FEATURES], demo["actual_label"])
    return fallback, FEATURES, True


def normalize_input(frame: pd.DataFrame, feature_names: list[str]) -> pd.DataFrame:
    clean = frame.copy()
    for column in feature_names:
        if column not in clean.columns:
            clean[column] = 0
        clean[column] = pd.to_numeric(clean[column], errors="coerce")
    return clean[feature_names].replace([np.inf, -np.inf], np.nan).fillna(0)


def severity_for(label: str, confidence: float) -> str:
    if label == "Normal":
        return "—"
    if confidence >= .90:
        return "Critical"
    if confidence >= .75:
        return "High"
    return "Medium"


def recommendation(label: str) -> str:
    actions = {
        "DoS Attack": "Review traffic volume and source patterns; escalate to the network team.",
        "Probe / Scan": "Review connection attempts and inspect exposed services and firewall logs.",
        "Suspicious / Other": "Validate the event against endpoint, authentication, and network logs.",
        "Normal": "No action suggested.",
    }
    return actions.get(label, "Investigate the record manually.")


def predict_frame(frame: pd.DataFrame, model, feature_names: list[str]) -> pd.DataFrame:
    output = frame.copy().reset_index(drop=True)
    x = normalize_input(output, feature_names)
    predicted = model.predict(x)
    if hasattr(model, "predict_proba"):
        probabilities = model.predict_proba(x)
        confidence = probabilities.max(axis=1)
    else:
        confidence = np.ones(len(output))
    output["predicted_label"] = predicted
    output["confidence"] = confidence.astype(float)
    output["severity"] = [
        severity_for(label, score) for label, score in zip(predicted, confidence)
    ]
    output["timestamp"] = datetime.now(timezone.utc).astimezone().strftime("%Y-%m-%d %H:%M:%S")
    output["recommended_action"] = [recommendation(label) for label in predicted]
    return output


def style_log(frame: pd.DataFrame):
    def color_row(row):
        threat = row.get("predicted_label", "Normal") != "Normal"
        color = "background-color: rgba(214,39,40,.16)" if threat else "background-color: rgba(46,160,67,.13)"
        return [color] * len(row)
    return frame.style.apply(color_row, axis=1)


def draw_dashboard(data: pd.DataFrame, threshold: float) -> None:
    total = len(data)
    normal = int((data["predicted_label"] == "Normal").sum()) if total else 0
    threats = total - normal
    rate = (threats / total * 100) if total else 0.0

    kpis = st.columns(4)
    kpis[0].metric(t("Total Packets Scanned"), f"{total:,}")
    kpis[1].metric(t("Normal Traffic"), f"{normal:,}")
    kpis[2].metric(t("Threats Detected"), f"{threats:,}")
    kpis[3].metric(t("Threat Rate (%)"), f"{rate:.1f}%")

    qualifying = data[
        (data["predicted_label"] != "Normal") & (data["confidence"] >= threshold)
    ] if total else data
    if not qualifying.empty:
        latest = qualifying.iloc[-1]
        st.markdown(
            f"""
            <div class="alert-box">
              <h3>🚨 {t("INTRUSION ALERT")}</h3>
              <b>{t("Timestamp")}:</b> {latest['timestamp']}<br>
              <b>{t("Attack Type")}:</b> {t(str(latest['predicted_label']))}<br>
              <b>{t("Severity")}:</b> {t(str(latest['severity']))}<br>
              <b>{t("Confidence")}:</b> {latest['confidence']:.1%}<br>
              <b>{t("Recommended manual action")}:</b> {t(str(latest['recommended_action']))}
            </div>
            """,
            unsafe_allow_html=True,
        )
    else:
        st.success(t("No intrusion alert currently meets the selected confidence threshold."))

    left, right = st.columns(2)
    with left:
        st.subheader(t("Traffic Distribution"))
        counts = data["predicted_label"].value_counts().rename_axis("class").reset_index(name="count")
        if not counts.empty:
            fig = px.pie(counts, names="class", values="count", hole=.52)
            fig.update_layout(legend_title_text=t("Traffic class"))
            fig.update_traces(textposition="inside", textinfo="percent+label")
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info(t("No traffic records yet."))
    with right:
        st.subheader(t("Threat Timeline"))
        timeline = data.copy()
        timeline["record_number"] = np.arange(1, len(timeline) + 1)
        timeline["event"] = np.where(timeline["predicted_label"] == "Normal", t("Normal"), t("Threat"))
        grouped = timeline.groupby(["record_number", "event"], as_index=False).size()
        if not grouped.empty:
            fig = px.bar(
                grouped, x="record_number", y="size", color="event",
                labels={"record_number": t("Packet number"), "size": t("Records"), "event": t("Detection")},
            )
            fig.update_layout(showlegend=True)
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info(t("The timeline will appear after traffic is scanned."))

    st.subheader(t("Live Traffic & Alert Log"))
    visible_columns = [
        c for c in ["timestamp", "predicted_label", "severity", "confidence",
                    "src_bytes", "dst_bytes", "count", "recommended_action"]
        if c in data.columns
    ]
    if not data.empty:
        st.dataframe(style_log(data[visible_columns].tail(300)), use_container_width=True, hide_index=True)
        alerts = data[data["predicted_label"] != "Normal"].copy()
        csv_bytes = alerts.to_csv(index=False).encode("utf-8")
        st.download_button(
            t("Download Alert Report (CSV)"), data=csv_bytes,
            file_name="ids_alert_report.csv", mime="text/csv",
        )
    else:
        st.info(t("No scanned traffic is available."))


def evaluation_tab(data: pd.DataFrame) -> None:
    st.subheader(t("Model Evaluation & Testing"))
    if "actual_label" not in data.columns:
        st.info(t("Evaluation metrics appear when the scanned CSV contains an actual_label column."))
        return
    valid = data["actual_label"].notna()
    actual = data.loc[valid, "actual_label"].astype(str)
    predicted = data.loc[valid, "predicted_label"].astype(str)
    if len(actual) == 0:
        st.warning(t("No non-empty actual_label values were found."))
        return
    acc = accuracy_score(actual, predicted)
    precision = precision_score(actual, predicted, average="weighted", zero_division=0)
    recall = recall_score(actual, predicted, average="weighted", zero_division=0)
    metrics = st.columns(3)
    metrics[0].metric(t("Accuracy"), f"{acc:.3f}")
    metrics[1].metric(t("Precision (weighted)"), f"{precision:.3f}")
    metrics[2].metric(t("Recall (weighted)"), f"{recall:.3f}")
    labels = sorted(set(actual) | set(predicted))
    matrix = confusion_matrix(actual, predicted, labels=labels)
    fig = px.imshow(
        matrix, x=labels, y=labels, text_auto=True, aspect="auto",
        labels=dict(x=t("Predicted label"), y=t("Actual label"), color=t("Records")),
        title=t("Confusion Matrix"),
    )
    st.plotly_chart(fig, use_container_width=True)
    st.caption(t("Metrics are computed only on rows that contain an actual_label value."))


def main() -> None:
    if "language_code" not in st.session_state:
        st.session_state.language_code = "en"
    if "traffic_log" not in st.session_state:
        st.session_state.traffic_log = pd.DataFrame()
    if "live_running" not in st.session_state:
        st.session_state.live_running = False

    with st.sidebar:
        st.markdown("### 🌐 " + t("Language / زبان / भाषा / اللغة"))
        language_choice = st.selectbox(
            t("Choose language"), list(LANGUAGES.keys()) + [t("Custom language code")],
            index=0, key="language_choice",
        )
        if language_choice == t("Custom language code"):
            custom_code = st.text_input(t("Language code (e.g. bn, tr, ja)"), value="ur")
            st.session_state.language_code = custom_code.strip() or "en"
        else:
            st.session_state.language_code = LANGUAGES[language_choice]
        inject_direction()

        st.divider()
        st.header(t("Control Center"))
        mode = st.radio(
            t("Operation Mode"),
            [t("Live Traffic Simulation"), t("Upload Network CSV File")],
        )
        speed = st.slider(t("Simulation speed (seconds per packet)"), .5, 3.0, 1.0, .5)
        threshold = st.slider(t("Confidence threshold for alerts"), .50, 1.0, .80, .05)
        if st.button(t("Start Simulation"), disabled=(mode != t("Live Traffic Simulation")), use_container_width=True):
            st.session_state.live_running = True
        if st.button(t("Stop Simulation"), use_container_width=True):
            st.session_state.live_running = False
        st.caption(t("Simulation is generated demo traffic, not a tap into a live network interface."))

    model, model_features, fallback_mode = load_detector()
    if fallback_mode:
        st.warning(t("Demo mode is active because ids_model.pkl was not found. Run python train_model.py to train and load the NSL-KDD model."))

    st.title("🛡️ " + t("AI-Based Network Intrusion Detection System"))
    st.caption(t("Passive network-traffic classification, monitoring, and alert reporting."))

    if mode == t("Upload Network CSV File"):
        upload = st.file_uploader(t("Upload a CSV containing network traffic features"), type=["csv"])
        if upload is not None:
            try:
                uploaded_df = pd.read_csv(upload)
                scanned = predict_frame(uploaded_df, model, model_features)
                st.session_state.traffic_log = scanned
                st.success(t("CSV scan completed.") + f" {len(scanned):,} " + t("records scanned."))
            except Exception as exc:
                st.error(t("Could not scan this CSV:") + f" {exc}")
    elif st.session_state.live_running:
        st.info(t("Live simulation is running. Use Stop Simulation in the sidebar to pause it."))

        @st.fragment(run_every=speed)
        def live_panel():
            if st.session_state.live_running:
                if SAMPLE_PATH.exists():
                    try:
                        pool = pd.read_csv(SAMPLE_PATH)
                    except Exception:
                        pool = make_demo_data(200)
                else:
                    pool = make_demo_data(200)
                index = random.randrange(len(pool))
                one = pool.iloc[[index]].copy()
                scanned = predict_frame(one, model, model_features)
                if "actual_label" in one.columns:
                    scanned["actual_label"] = one["actual_label"].values
                st.session_state.traffic_log = pd.concat(
                    [st.session_state.traffic_log, scanned], ignore_index=True
                ).tail(1000)
            draw_dashboard(st.session_state.traffic_log, threshold)

        live_panel()
    else:
        st.info(t("Choose Start Simulation to generate demo packets, or select CSV upload mode."))
        if not st.session_state.traffic_log.empty:
            draw_dashboard(st.session_state.traffic_log, threshold)

    # In upload mode, show dashboard for the just-scanned batch.
    if mode == t("Upload Network CSV File") and not st.session_state.traffic_log.empty:
        draw_dashboard(st.session_state.traffic_log, threshold)

    tab1, tab2, tab3 = st.tabs([
        t("Live Monitoring & Intrusion Alerts"),
        t("Model Evaluation & Testing"),
        t("User Guide & System Limitations"),
    ])
    with tab1:
        st.subheader(t("Monitoring snapshot"))
        if not st.session_state.traffic_log.empty:
            draw_dashboard(st.session_state.traffic_log, threshold)
        else:
            st.info(t("No records yet. Start the simulation or upload a CSV to begin."))
    with tab2:
        if not st.session_state.traffic_log.empty:
            evaluation_tab(st.session_state.traffic_log)
        else:
            st.info(t("Scan traffic with an actual_label column to calculate evaluation metrics."))
    with tab3:
        st.subheader(t("How to use this application"))
        guide = [
            "1. Select your preferred language in the sidebar.",
            "2. Choose Live Traffic Simulation for generated demonstration records, or Upload Network CSV File for your own CSV.",
            "3. For simulation, select a speed and confidence threshold, then press Start Simulation. Press Stop Simulation to pause.",
            "4. Review the traffic distribution, threat timeline, and color-coded event log.",
            "5. Download the alert report as a CSV. For evaluation metrics, include an actual_label column in your test CSV.",
        ]
        for item in guide:
            st.write(t(item))
        st.subheader(t("System scope and limitations"))
        limitations = [
            "This is a passive AI detection and monitoring web dashboard; it does not automatically block network packets.",
            "It does not capture packets from a network interface. Live mode is a simulation; CSV mode analyzes records supplied by the user.",
            "The model is trained on NSL-KDD, a historical benchmark dataset. Its patterns may not represent modern enterprise traffic.",
            "The ten selected features are a simplified subset. CSV inputs must use matching feature column names; missing features are filled with zero.",
            "Predictions are decision-support signals, not proof of compromise. Investigate alerts with firewall, endpoint, authentication, and packet-capture evidence.",
            "Google Translate requires internet access. Translation failures fall back to English, and translated wording should be reviewed before operational use.",
            "For production use, add authentication, authorization, audit logging, secure storage, privacy controls, monitoring, model validation, and a real telemetry ingestion pipeline.",
            "Do not upload sensitive production traffic unless your organization's data-handling and privacy policies permit it.",
        ]
        for item in limitations:
            st.warning(t(item))


if __name__ == "__main__":
    main()
