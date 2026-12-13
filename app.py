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


