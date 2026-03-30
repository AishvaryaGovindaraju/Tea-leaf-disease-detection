# train_model.py
import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
import numpy as np

print("Loading data...")
try:
    X = joblib.load("X_features.pkl")
    y = joblib.load("y_labels.pkl")
    class_names = joblib.load("class_names.pkl")
    print(f"Loaded: X shape {X.shape}, y shape {y.shape}, classes {len(class_names)}")
except Exception as e:
    print(f"Load error: {e}")
    exit()

print(f"Training on {X.shape[0]} images...")

try:
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
    print(f"Split: Train {X_train.shape[0]}, Test {X_test.shape[0]}")
except Exception as e:
    print(f"Split error: {e}")
    exit()

try:
    rf = RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1)  # Reduced for speed
    print("Fitting model...")
    rf.fit(X_train, y_train)
    print("Fit complete!")
except Exception as e:
    print(f"Fit error: {e}")
    exit()

joblib.dump(rf, "tea_disease_model.pkl")
print("Model saved!")

try:
    y_pred = rf.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    print(f"\nACCURACY: {acc:.4f} ({acc*100:.2f}%)")
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, target_names=class_names))
except Exception as e:
    print(f"Predict error: {e}")