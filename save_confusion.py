# save_confusion.py - Generates confusion matrix for 90.52% model
import joblib
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns

# Load data
X = joblib.load("X_features.pkl")
y = joblib.load("y_labels.pkl")
class_names = joblib.load("class_names.pkl")

# Same split as training (random_state=42 for reproducibility)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)

# Load model
rf = joblib.load("tea_disease_model.pkl")

# Predict
y_pred = rf.predict(X_test)

# Confusion matrix
cm = confusion_matrix(y_test, y_pred)

# Plot & save
plt.figure(figsize=(8,6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=class_names, yticklabels=class_names)
plt.title('Confusion Matrix (Accuracy: 90.52%)')
plt.ylabel('True')
plt.xlabel('Predicted')
plt.tight_layout()
plt.savefig("confusion_matrix_90_52.png", dpi=300, bbox_inches='tight')
plt.close()

print("confusion_matrix_90_52.png saved!")