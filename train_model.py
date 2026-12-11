"""
Train an NSL-KDD Random Forest intrusion detector.

Downloads KDDTrain+.txt and KDDTest+.txt, selects ten numeric features,
maps fine-grained attack labels to four classes, evaluates the model, and
writes ids_model.pkl plus a balanced sample_traffic.csv beside this script.
"""
from __future__ import annotations

import io
import sys
import urllib.request
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
from sklearn.preprocessing import LabelEncoder

BASE_DIR = Path(__file__).resolve().parent
TRAIN_URLS = [
    "https://raw.githubusercontent.com/defcom17/NSL_KDD/master/KDDTrain%2B.txt",
]
TEST_URLS = [
    "https://raw.githubusercontent.com/defcom17/NSL_KDD/master/KDDTest%2B.txt",
]
FEATURES = [
    "duration", "src_bytes", "dst_bytes", "wrong_fragment", "hot",
    "num_failed_logins", "logged_in", "count", "srv_count", "serror_rate",
]
COLUMNS = [
    "duration", "protocol_type", "service", "flag", "src_bytes", "dst_bytes",
    "land", "wrong_fragment", "urgent", "hot", "num_failed_logins",
    "logged_in", "num_compromised", "root_shell", "su_attempted",
    "num_root", "num_file_creations", "num_shells", "num_access_files",
    "num_outbound_cmds", "is_host_login", "is_guest_login", "count",
    "srv_count", "serror_rate", "srv_serror_rate", "rerror_rate",
    "srv_rerror_rate", "same_srv_rate", "diff_srv_rate", "srv_diff_host_rate",
    "dst_host_count", "dst_host_srv_count", "dst_host_same_srv_rate",
    "dst_host_diff_srv_rate", "dst_host_same_src_port_rate",
    "dst_host_srv_diff_host_rate", "dst_host_serror_rate",
    "dst_host_srv_serror_rate", "dst_host_rerror_rate",
    "dst_host_srv_rerror_rate", "label", "difficulty",
]
ATTACK_GROUPS = {
    "DoS Attack": {
        "back", "land", "neptune", "pod", "smurf", "teardrop", "mailbomb",
        "apache2", "processtable", "udpstorm", "worm",
    },
    "Probe / Scan": {
        "satan", "ipsweep", "nmap", "portsweep", "mscan", "saint",
    },
}


def download_text(urls: list[str], description: str) -> str:
    errors = []
    for url in urls:
        try:
            request = urllib.request.Request(
                url, headers={"User-Agent": "Mozilla/5.0 (compatible; NSL-KDD-IDS/1.0)"}
            )
            with urllib.request.urlopen(request, timeout=45) as response:
                return response.read().decode("utf-8", errors="replace")
        except Exception as exc:  # try the next mirror
            errors.append(f"{url}: {exc}")
    raise RuntimeError(
        f"Could not download {description}. Check internet access or place the "
        f"official file in {BASE_DIR}. Details: {'; '.join(errors)}"
    )


def load_dataset(filename: str, urls: list[str]) -> pd.DataFrame:
    local_path = BASE_DIR / filename
    if local_path.exists():
        raw = pd.read_csv(local_path, header=None, names=COLUMNS)
    else:
        content = download_text(urls, filename)
        raw = pd.read_csv(io.StringIO(content), header=None, names=COLUMNS)
    # NSL-KDD labels can be written with a trailing period.
    raw["label"] = raw["label"].astype(str).str.strip().str.rstrip(".")
    return raw


def map_attack(label: str) -> str:
    label = str(label).strip().lower().rstrip(".")
    if label == "normal":
        return "Normal"
    for category, attacks in ATTACK_GROUPS.items():
        if label in attacks:
            return category
    return "Suspicious / Other"


def prepare(raw: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    missing = [column for column in FEATURES + ["label"] if column not in raw.columns]
    if missing:
        raise ValueError(f"Dataset is missing required columns: {missing}")
    x = raw[FEATURES].apply(pd.to_numeric, errors="coerce")
    x = x.replace([np.inf, -np.inf], np.nan).fillna(0)
    y = raw["label"].map(map_attack)
    return x.astype(np.float32), y.astype(str)


def main() -> None:
    print("Downloading/loading NSL-KDD data...")
    train_raw = load_dataset("KDDTrain+.txt", TRAIN_URLS)
    test_raw = load_dataset("KDDTest+.txt", TEST_URLS)

    x_train, y_train = prepare(train_raw)
    x_test, y_test = prepare(test_raw)

    print(f"Training rows: {len(x_train):,} | Test rows: {len(x_test):,}")
    print("Training Random Forest...")
    model = RandomForestClassifier(
        n_estimators=300,
        max_depth=None,
        min_samples_split=2,
        min_samples_leaf=1,
        class_weight="balanced_subsample",
        random_state=42,
        n_jobs=-1,
    )
    model.fit(x_train, y_train)

    predictions = model.predict(x_test)
    accuracy = accuracy_score(y_test, predictions)
    print(f"\nTest accuracy: {accuracy:.4f} ({accuracy * 100:.2f}%)")
    print("\nClassification report:")
    print(classification_report(y_test, predictions, zero_division=0))

    artifact = {
        "model": model,
        "features": FEATURES,
        "classes": list(model.classes_),
        "dataset": "NSL-KDD",
        "model_type": "RandomForestClassifier",
        "random_state": 42,
    }
    model_path = BASE_DIR / "ids_model.pkl"
    joblib.dump(artifact, model_path)
    print(f"Saved model: {model_path}")

    # Build a representative, exactly balanced sample when each class exists.
    test_for_sample = x_test.copy()
    test_for_sample["actual_label"] = y_test.values
    class_frames = []
    per_class = max(1, 200 // max(1, y_test.nunique()))
    for category in ["Normal", "DoS Attack", "Probe / Scan", "Suspicious / Other"]:
        subset = test_for_sample[test_for_sample["actual_label"] == category]
        if not subset.empty:
            class_frames.append(
                subset.sample(n=min(per_class, len(subset)), random_state=42)
            )
    if not class_frames:
        raise RuntimeError("No labelled test rows were available for sample export.")
    sample = pd.concat(class_frames, ignore_index=True)
    if len(sample) < 200:
        remaining = test_for_sample.drop(index=sample.index, errors="ignore")
        if not remaining.empty:
            extra = remaining.sample(
                n=min(200 - len(sample), len(remaining)), random_state=42
            )
            sample = pd.concat([sample, extra], ignore_index=True)
    sample = sample.sample(frac=1, random_state=42).head(200).reset_index(drop=True)
    sample.to_csv(BASE_DIR / "sample_traffic.csv", index=False)
    print(f"Saved {len(sample)} sample test rows: {BASE_DIR / 'sample_traffic.csv'}")


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        print(f"\nTraining failed: {error}", file=sys.stderr)
        raise
