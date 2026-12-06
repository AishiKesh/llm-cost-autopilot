import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
from feature_extractor import extract_prompt_features

# 1. Load the labeled dataset
df = pd.read_csv("labeled_dataset.csv")

# 2. Extract numerical features for every prompt
features_list = [extract_prompt_features(p) for p in df["prompt"]]
X = pd.DataFrame(features_list)
y = df["tier"]

# 3. Split into 80% training and 20% held-out testing sets
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# 4. Initialize and train the Random Forest classifier
clf = RandomForestClassifier(n_estimators=100, random_state=42)
clf.fit(X_train, y_train)

# 5. Evaluate on the held-out test set
y_pred = clf.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)

print("=== Phase 2 Classifier Evaluation ===")
print(f"Held-out Test Accuracy: {accuracy * 100:.2f}% (Target: >80%)\n")
print("Confusion Matrix (Rows = Actual Tier, Cols = Predicted Tier):")
print(confusion_matrix(y_test, y_pred))
print("\nDetailed Classification Report:")
print(classification_report(y_test, y_pred))

# 6. Persist the trained model to disk
joblib.dump(clf, "classifier.pkl")
print("Saved trained classifier to 'classifier.pkl'!")

import json

metrics_summary = {
    "held_out_accuracy_percent": round(accuracy * 100, 2),
    "confusion_matrix": confusion_matrix(y_test, y_pred, labels=[1, 2, 3]).tolist(),
    "labels": ["Tier 1 (Simple)", "Tier 2 (Moderate)", "Tier 3 (Complex)"]
}

with open("phase2_metrics.json", "w") as f:
    json.dump(metrics_summary, f, indent=2)

print("Saved evaluation metrics to 'phase2_metrics.json'!")