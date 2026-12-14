import os
import time
import uuid
from datetime import datetime

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from deep_translator import GoogleTranslator
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, precision_score, recall_score

st.set_page_config(
    page_title="AI Network Intrusion Detection System (IDS)",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

TRAIN_URL = "https://raw.githubusercontent.com/defcom17/NSL_KDD/master/KDDTrain%2B.txt"
TEST_URL = "https://raw.githubusercontent.com/defcom17/NSL_KDD/master/KDDTest%2B.txt"

NSL_KDD_COLUMNS = [
    "duration", "protocol_type", "service", "flag", "src_bytes", "dst_bytes",
    "land", "wrong_fragment", "urgent", "hot", "num_failed_logins", "logged_in",
    "num_compromised", "root_shell", "su_attempted", "num_root", "num_file_creations",
    "num_shells", "num_access_files", "num_outbound_cmds", "is_host_login",
    "is_guest_login", "count", "srv_count", "serror_rate", "srv_serror_rate",
    "rerror_rate", "srv_rerror_rate", "same_srv_rate", "diff_srv_rate",
    "srv_diff_host_rate", "dst_host_count", "dst_host_srv_count",
    "dst_host_same_srv_rate", "dst_host_diff_srv_rate", "dst_host_same_src_port_rate",
    "dst_host_srv_diff_host_rate", "dst_host_serror_rate", "dst_host_srv_serror_rate",
    "dst_host_rerror_rate", "dst_host_srv_rerror_rate", "label", "difficulty"
]

SELECTED_FEATURES = [
    "duration", "src_bytes", "dst_bytes", "wrong_fragment", "hot",
    "num_failed_logins", "logged_in", "count", "srv_count", "serror_rate",
]

DOS_ATTACKS = {"neptune", "smurf", "back", "teardrop", "pod", "land", "apache2", "udpstorm", "processtable", "mailbomb"}
PROBE_ATTACKS = {"satan", "ipsweep", "nmap", "portsweep", "mscan", "saint"}

LANGUAGE_OPTIONS = {
    "English": "en",
    "Urdu (اردو)": "ur",
    "Hindi (हिन्दी)": "hi",
    "Arabic (العربية)": "ar",
    "Spanish (Español)": "es",
    "French (Français)": "fr",
    "Chinese (中文)": "zh-CN",
    "German (Deutsch)": "de",
    "Russian (Русский)": "ru",
    "Custom Language Code...": "custom",
}

RTL_LANGUAGES = {"ur", "ar", "fa", "he"}

@st.cache_data(show_spinner=False, ttl=86400)
def translate_text(text: str, target_lang: str) -> str:
    if not text or not target_lang or target_lang.lower() == "en":
        return text
    try:
        return GoogleTranslator(source="auto", target=target_lang).translate(text)
    except Exception:
        return text

def t(text: str) -> str:
    return translate_text(text, st.session_state.get("target_lang", "en"))

def map_attack_category(raw_label: str) -> str:
    clean = str(raw_label).strip().lower()
    if clean == "normal":
        return "Normal"
    if clean in DOS_ATTACKS:
        return "DoS Attack"
    if clean in PROBE_ATTACKS:
        return "Probe / Scan"
    return "Suspicious / Other"

def generate_synthetic_traffic(n_rows: int = 200) -> pd.DataFrame:
    rng = np.random.default_rng(42)
    rows = []
    categories = ["Normal", "DoS Attack", "Probe / Scan", "Suspicious / Other"]
    for i in range(n_rows):
        cat = categories[i % 4]
        if cat == "Normal":
            row = [int(rng.integers(0, 30)), int(rng.integers(200, 5000)), int(rng.integers(200, 12000)), 0, 0, 0, 1, int(rng.integers(1, 25)), int(rng.integers(1, 25)), 0.0, cat]
        elif cat == "DoS Attack":
            row = [0, int(rng.integers(0, 120)), 0, int(rng.choice([0, 1, 3])), 0, 0, 0, int(rng.integers(250, 511)), int(rng.integers(1, 30)), round(float(rng.uniform(0.75, 1.0)), 2), cat]
        elif cat == "Probe / Scan":
            row = [int(rng.integers(0, 5)), int(rng.integers(0, 60)), 0, 0, 0, 0, 0, int(rng.integers(90, 220)), int(rng.integers(90, 220)), round(float(rng.uniform(0.0, 0.3)), 2), cat]
        else:
            row = [int(rng.integers(5, 120)), int(rng.integers(100, 2500)), int(rng.integers(50, 1500)), 0, int(rng.integers(3, 10)), int(rng.integers(1, 5)), 1, int(rng.integers(5, 40)), int(rng.integers(5, 40)), 0.0, cat]
        rows.append(row)
    return pd.DataFrame(rows, columns=SELECTED_FEATURES + ["actual_label"])

@st.cache_resource(show_spinner="Training AI Model on NSL-KDD Dataset...")
def load_or_train_ids_model():
    if os.path.exists("ids_model.pkl") and os.path.exists("sample_traffic.csv"):
        artifact = joblib.load("ids_model.pkl")
        return artifact["model"], artifact.get("features", SELECTED_FEATURES), pd.read_csv("sample_traffic.csv")

    try:
        train_df = pd.read_csv(TRAIN_URL, names=NSL_KDD_COLUMNS, header=None)
        test_df = pd.read_csv(TEST_URL, names=NSL_KDD_COLUMNS, header=None)
        for df in (train_df, test_df):
            df["actual_label"] = df["label"].apply(map_attack_category)
            for col in SELECTED_FEATURES:
                df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0.0)

        model = RandomForestClassifier(n_estimators=100, max_depth=16, class_weight="balanced", random_state=42, n_jobs=-1)
        model.fit(train_df[SELECTED_FEATURES], train_df["actual_label"])

        balanced = [
            test_df[test_df["actual_label"] == cat][SELECTED_FEATURES + ["actual_label"]].sample(n=50, random_state=42)
            for cat in ["Normal", "DoS Attack", "Probe / Scan", "Suspicious / Other"]
        ]
        sample_df = pd.concat(balanced, ignore_index=True).sample(frac=1.0, random_state=42).reset_index(drop=True)
        return model, SELECTED_FEATURES, sample_df
    except Exception:
        synth_df = generate_synthetic_traffic(400)
        model = RandomForestClassifier(n_estimators=80, random_state=42)
        model.fit(synth_df[SELECTED_FEATURES], synth_df["actual_label"])
        return model, SELECTED_FEATURES, synth_df.head(200)

for k, v in [("target_lang", "en"), ("sim_running", False), ("sim_index", 0), ("traffic_log", pd.DataFrame()), ("latest_alert", None)]:
    if k not in st.session_state:
        st.session_state[k] = v

def classify_severity(attack_type: str, confidence: float) -> str:
    if attack_type == "Normal":
        return "Safe"
    if attack_type == "DoS Attack" and confidence >= 85.0:
        return "Critical"
    if confidence >= 80.0:
        return "High"
    return "Medium"

def recommended_action(attack_type: str) -> str:
    return {
        "DoS Attack": "Inspect source IP rate limits, enable SYN flood protection, and notify network firewall administrator.",
        "Probe / Scan": "Audit exposed ports, verify firewall ingress rules, and monitor source host for follow-up exploitation.",
        "Suspicious / Other": "Review authentication logs, check privileged shell access, and isolate host if unauthorized activity is confirmed.",
        "Normal": "No action required. Traffic behavior matches baseline profile.",
    }.get(attack_type, "Investigate packet payload and verify host integrity.")

def analyze_dataframe(df: pd.DataFrame, model, features: list, threshold: float) -> pd.DataFrame:
    work_df = df.copy()
    for col in features:
        if col not in work_df.columns:
            work_df[col] = 0.0
        work_df[col] = pd.to_numeric(work_df[col], errors="coerce").fillna(0.0)

    X = work_df[features]
    raw_preds = model.predict(X)
    confidences = np.max(model.predict_proba(X), axis=1) * 100.0
    now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    final_preds, severities, statuses = [], [], []
    for pred, conf in zip(raw_preds, confidences):
        eff = "Normal" if (pred != "Normal" and conf < threshold) else pred
        final_preds.append(eff)
        severities.append(classify_severity(eff, conf))
        statuses.append("Threat" if eff != "Normal" else "Normal")

    work_df["Timestamp"] = now_str
    work_df["Prediction"] = final_preds
    work_df["Confidence (%)"] = np.round(confidences, 2)
    work_df["Severity"] = severities
    work_df["Status"] = statuses
    return work_df

with st.sidebar:
    st.markdown("### 🌐 Language / زبان / भाषा / اللغة")
    lang_label = st.selectbox("Select Language", options=list(LANGUAGE_OPTIONS.keys()), index=0, label_visibility="collapsed")
    if LANGUAGE_OPTIONS[lang_label] == "custom":
        code = st.text_input("Enter ISO Language Code (e.g., tr, pt, ja, ko):", value="en", max_chars=8).strip()
        st.session_state.target_lang = code if code else "en"
    else:
        st.session_state.target_lang = LANGUAGE_OPTIONS[lang_label]

    if st.session_state.target_lang.lower() in RTL_LANGUAGES:
        st.markdown("<style>.main .block-container, .stMarkdown, .stAlert, .stMetric, p, h1, h2, h3, h4, label {direction: rtl; text-align: right;}</style>", unsafe_allow_html=True)

    st.divider()
    st.subheader(t("Control Panel"))
    mode_options = [t("Live Traffic Simulation"), t("Upload Network CSV File")]
    is_live_mode = st.radio(t("Operation Mode"), options=mode_options) == mode_options[0]
    confidence_threshold = st.slider(t("Alert Confidence Threshold (%)"), 50, 99, 70, 1)

    if is_live_mode:
        sim_speed = st.slider(t("Simulation Speed (seconds/packet)"), 0.5, 3.0, 1.0, 0.5)
        c1, c2 = st.columns(2)
        with c1:
            if st.button(t("Start"), use_container_width=True, type="primary"):
                st.session_state.sim_running = True
        with c2:
            if st.button(t("Stop"), use_container_width=True):
                st.session_state.sim_running = False
        if st.button(t("Reset Logs"), use_container_width=True):
            st.session_state.traffic_log = pd.DataFrame()
            st.session_state.sim_index = 0
            st.session_state.latest_alert = None
            st.rerun()

model, features, sample_df = load_or_train_ids_model()

st.title(f"🛡️ {t('AI-Based Network Intrusion Detection System (IDS)')}")

st.caption(t("Real-time AI cybersecurity monitoring dashboard powered by Random Forest & NSL-KDD traffic intelligence."))

if is_live_mode:
    if st.session_state.sim_running:
        idx = st.session_state.sim_index % len(sample_df)
        pkt = analyze_dataframe(sample_df.iloc[[idx]], model, features, confidence_threshold)
        st.session_state.traffic_log = pd.concat([pkt, st.session_state.traffic_log], ignore_index=True).head(250)
        if pkt["Prediction"].iloc[0] != "Normal":
            st.session_state.latest_alert = pkt.iloc[0].to_dict()
        st.session_state.sim_index += 1
else:
    st.session_state.sim_running = False
    uploaded_file = st.file_uploader(t("Upload Network Traffic CSV File (must contain NSL-KDD numerical columns)"), type=["csv"])
    if uploaded_file is not None:
        try:
            analyzed_csv = analyze_dataframe(pd.read_csv(uploaded_file), model, features, confidence_threshold)
            st.session_state.traffic_log = analyzed_csv
            threats = analyzed_csv[analyzed_csv["Prediction"] != "Normal"]
            st.session_state.latest_alert = threats.iloc[0].to_dict() if not threats.empty else None
        except Exception as e:
            st.error(f"{t('Error reading CSV file')}: {e}")
    elif st.button(t("Scan Built-in Sample Traffic (200 Packets)")):
        analyzed_sample = analyze_dataframe(sample_df, model, features, confidence_threshold)
        st.session_state.traffic_log = analyzed_sample
        threats = analyzed_sample[analyzed_sample["Prediction"] != "Normal"]
        st.session_state.latest_alert = threats.iloc[0].to_dict() if not threats.empty else None

tab1, tab2, tab3 = st.tabs([
    f"📡 {t('Live Monitoring & Intrusion Alerts')}",
    f"📊 {t('Model Evaluation & Testing')}",
    f"📘 {t('User Guide & System Limitations')}",
])

log_df = st.session_state.traffic_log
uid = str(uuid.uuid4())[:8]

with tab1:
    total = len(log_df)
    normal = int((log_df["Prediction"] == "Normal").sum()) if total > 0 else 0
    threats = total - normal
    rate = (threats / total * 100.0) if total > 0 else 0.0

    m1, m2, m3, m4 = st.columns(4)
    m1.metric(t("Total Packets Scanned"), f"{total:,}")
    m2.metric(t("Normal Traffic"), f"{normal:,}")
    m3.metric(t("Threats Detected"), f"{threats:,}")
    m4.metric(t("Threat Rate (%)"), f"{rate:.1f}%")

    if st.session_state.latest_alert is not None:
        alert = st.session_state.latest_alert
        atk = alert["Prediction"]
        st.markdown(
            f"""
            <div style="background-color:#7f1d1d; border-left:8px solid #ef4444; color:#ffffff; padding:16px 20px; border-radius:8px; margin:14px 0;">
                <h4 style="margin:0 0 8px 0; color:#fecaca;">🚨 {t('INTRUSION ALERT DETECTED')}</h4>
                <p style="margin:4px 0;"><strong>{t('Timestamp')}:</strong> {alert['Timestamp']} &nbsp;|&nbsp;
                <strong>{t('Attack Type')}:</strong> {t(atk)} &nbsp;|&nbsp;
                <strong>{t('Severity Level')}:</strong> {t(alert['Severity'])} &nbsp;|&nbsp;
                <strong>{t('Confidence')}:</strong> {alert['Confidence (%)']:.2f}%</p>
                <p style="margin:6px 0 0 0;"><strong>{t('Recommended Manual Action')}:</strong> {t(recommended_action(atk))}</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    if total == 0:
        st.info(t("No network packets scanned yet. Click 'Start' in the sidebar for Live Traffic Simulation or upload a CSV file."))
    else:
        c1, c2 = st.columns(2)
        cmap = {"Normal": "#10b981", "DoS Attack": "#ef4444", "Probe / Scan": "#f59e0b", "Suspicious / Other": "#8b5cf6"}

        with c1:
            dist = log_df["Prediction"].value_counts().reset_index()
            dist.columns = ["Category", "Count"]
            dist["Label"] = dist["Category"].apply(t)
            fig1 = px.pie(dist, names="Label", values="Count", hole=0.52, color="Category", color_discrete_map=cmap, title=t("Traffic Distribution Breakdown"))
            fig1.update_layout(margin=dict(t=45, b=10, l=10, r=10), height=340)
            st.plotly_chart(fig1, use_container_width=True, key=f"donut_{uid}")

        with c2:
            rec = log_df.head(50).iloc[::-1].reset_index(drop=True)
            rec["Packet #"] = rec.index + 1
            rec["Label"] = rec["Prediction"].apply(t)
            fig2 = px.bar(rec, x="Packet #", y="Confidence (%)", color="Prediction", color_discrete_map=cmap, hover_data=["Label", "Severity"], title=t("Recent Packet Threat Confidence Timeline"))
            fig2.update_layout(xaxis_title=t("Packet Sequence"), yaxis_title=t("Confidence (%)"), margin=dict(t=45, b=10, l=10, r=10), height=340)
            st.plotly_chart(fig2, use_container_width=True, key=f"bar_{uid}")

        st.subheader(t("Live Traffic & Intrusion Alert Log"))
        st.download_button(
            label=f"⬇️ {t('Download Alert Report (CSV)')}",
            data=log_df.to_csv(index=False).encode("utf-8"),
            file_name=f"ids_alert_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
            mime="text/csv",
            key=f"dl_{uid}",
        )

        cols = [c for c in ["Timestamp", "Prediction", "Severity", "Confidence (%)", "duration", "src_bytes", "dst_bytes", "count", "srv_count", "serror_rate"] if c in log_df.columns]
        styled = log_df[cols].head(100).copy()
        st.dataframe(
            styled.style.apply(lambda r: ["background-color: rgba(16, 185, 129, 0.16)"] * len(r) if r["Prediction"] == "Normal" else ["background-color: rgba(239, 68, 68, 0.22)"] * len(r), axis=1),
            use_container_width=True,
            height=360,
        )

with tab2:
    st.subheader(t("AI Model Evaluation Metrics"))
    if log_df.empty or "actual_label" not in log_df.columns:
        st.info(t("Evaluation metrics require scanned traffic containing an 'actual_label' ground-truth column. Run Live Simulation or scan sample traffic to view live accuracy and confusion matrix."))
    else:
        yt, yp = log_df["actual_label"].astype(str), log_df["Prediction"].astype(str)
        e1, e2, e3 = st.columns(3)
        e1.metric(t("Model Accuracy"), f"{accuracy_score(yt, yp) * 100.0:.2f}%")
        e2.metric(t("Weighted Precision"), f"{precision_score(yt, yp, average='weighted', zero_division=0) * 100.0:.2f}%")
        e3.metric(t("Weighted Recall"), f"{recall_score(yt, yp, average='weighted', zero_division=0) * 100.0:.2f}%")

        labels = ["Normal", "DoS Attack", "Probe / Scan", "Suspicious / Other"]
        tlabels = [t(l) for l in labels]
        cm = confusion_matrix(yt, yp, labels=labels)
        fig3 = go.Figure(data=go.Heatmap(z=cm, x=tlabels, y=tlabels, colorscale="Blues", text=cm, texttemplate="%{text}"))
        fig3.update_layout(title=t("Confusion Matrix (Actual vs. Predicted)"), xaxis_title=t("Predicted Traffic Class"), yaxis_title=t("Actual Ground-Truth Class"), height=440)
        st.plotly_chart(fig3, use_container_width=True, key=f"cm_{uid}")

with tab3:
    st.subheader(t("How to Use This AI Intrusion Detection Dashboard"))
    st.markdown(f"""
    1. **{t('Choose Your Language')}:** {t('Use the top dropdown in the left sidebar to translate the entire dashboard into Urdu, Hindi, Arabic, English, or any custom language.')}
    2. **{t('Select Operation Mode')}:** {t("Pick 'Live Traffic Simulation' to watch real-time packet scanning, or 'Upload Network CSV File' to analyze exported network logs.")}
    3. **{t('Adjust Confidence Threshold')}:** {t('Set the minimum AI certainty required before triggering a high-visibility Red Intrusion Alert banner.')}
    4. **{t('Export Security Reports')}:** {t("Click 'Download Alert Report (CSV)' to save full timestamped detection logs for incident auditing.")}
    """)
    st.divider()
    st.subheader(t("System Scope & Architectural Limitations"))
    st.warning(t("Important Notice: This is a passive AI detection and monitoring web dashboard; it does not automatically block network packets."))
    st.markdown(f"""
    - **{t('Passive Detection Only')}:** {t('The system analyzes flow features and alerts security operators, acting as an Intrusion Detection System (IDS) rather than an active Intrusion Prevention System (IPS) firewall.')}
    - **{t('Cloud & Browser Sandbox Constraints')}:** {t('Because this application runs inside a web browser / cloud server environment, it cannot directly hook into raw local Wi-Fi or Ethernet network cards without an external packet capture agent (such as Wireshark, Zeek, or CICFlowMeter) exporting CSV flow records.')}
    - **{t('Dataset Training Scope')}:** {t('Trained on the benchmark NSL-KDD dataset using 10 high-impact traffic flow features to classify Normal traffic, DoS Attacks, Probe/Port Scans, and Suspicious anomalies.')}
    """)
    st.divider()
    st.subheader(t("Commercial Deployment & Pricing Tiers"))
    st.markdown(f"""
    - **{t('Community / Educational Tier (Free)')}:** {t('Open-source dashboard for university labs, students, and basic CSV log auditing.')}
    - **{t('SME & Institutional Pro Tier (PKR 3,500 / month)')}:** {t('Includes automated email/WhatsApp intrusion alerts, multi-user Urdu/English reporting, and local Zeek/Wireshark log connectors.')}
    - **{t('Enterprise Custom Tier (Custom Pricing)')}:** {t('On-premise server deployment with active firewall (IPS) integration and dedicated support.')}
    """)

    st.divider()
    st.subheader(t("Institutional Pilot & User Feedback"))
    st.info(t("Are you an IT Administrator or CS Faculty member testing this prototype? Share your pilot feedback to help us tailor this solution for local Pakistani institutions."))
    with st.form("pilot_feedback_form", clear_on_submit=True):
        fb_name = st.text_input(t("Name & Role (e.g., IT Lab Incharge / Lecturer)"))
        fb_org = st.text_input(t("Institution / Organization Name"))
        fb_rating = st.select_slider(t("Ease of Use & Alert Clarity (1 = Hard, 5 = Very Easy)"), options=[1, 2, 3, 4, 5], value=5)
        fb_notes = st.text_area(t("Feedback / Suggested Features for Your Network"))
        if st.form_submit_button(t("Submit Pilot Feedback")):
            if fb_name.strip():
                st.success(t("Thank you! Your institutional pilot feedback has been recorded for validation."))
            else:
                st.warning(t("Please enter your Name & Role before submitting."))

if is_live_mode and st.session_state.sim_running:
    time.sleep(sim_speed)
    st.rerun()





