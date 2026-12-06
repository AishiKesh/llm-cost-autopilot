import json
import os
import joblib
import pandas as pd
from datetime import datetime
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from feature_extractor import extract_prompt_features

DATASET_FILE = "labeled_dataset.csv"
FAILURES_FILE = "routing_failures.json"
ESCALATIONS_FILE = "escalation_logs.json"
MODEL_FILE = "classifier.pkl"

def _load_and_archive(filepath: str) -> list:
    if not os.path.exists(filepath):
        return []
    with open(filepath, "r", encoding="utf-8") as f:
        try:
            records = json.load(f)
        except json.JSONDecodeError:
            records = []
    if records:
        archive_name = f"processed_{os.path.splitext(filepath)[0]}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
        os.rename(filepath, archive_name)
        print(f"Archived {len(records)} record(s) from '{filepath}' -> '{archive_name}'")
    return records

def retrain_from_failures():
    failures = _load_and_archive(FAILURES_FILE)
    escalations = _load_and_archive(ESCALATIONS_FILE)
    all_mistakes = failures + escalations

    if not all_mistakes:
        print("No new routing failures or escalations found. Classifier is already up to date!")
        return

    df_existing = pd.read_csv(DATASET_FILE)

    # Convert every misrouted prompt into Tier-3 training examples (weighted 3x)
    new_examples = []
    for item in all_mistakes:
        for _ in range(3):
            new_examples.append({
                "prompt": item["prompt"],
                "tier": item.get("correct_tier", 3)
            })

    df_updated = pd.concat([df_existing, pd.DataFrame(new_examples)], ignore_index=True)
    df_updated.to_csv(DATASET_FILE, index=False)

    X = pd.DataFrame([extract_prompt_features(p) for p in df_updated["prompt"]])
    y = df_updated["tier"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    clf = RandomForestClassifier(n_estimators=100, random_state=42)
    clf.fit(X_train, y_train)

    acc = accuracy_score(y_test, clf.predict(X_test)) * 100
    joblib.dump(clf, MODEL_FILE)

    print("\n=== Phase 3 Flywheel Retraining Complete ===")
    print(f"Ingested {len(all_mistakes)} misrouted prompt(s) into '{DATASET_FILE}'.")
    print(f"Updated Classifier Accuracy: {acc:.2f}%")
    print(f"Saved improved model to '{MODEL_FILE}'!")

if __name__ == "__main__":
    retrain_from_failures()