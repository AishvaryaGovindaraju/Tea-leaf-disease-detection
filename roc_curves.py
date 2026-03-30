# roc_curves.py - Generates Fig. 6 for your IEEE paper
from sklearn.metrics import roc_curve, auc
from sklearn.preprocessing import label_binarize
from sklearn.model_selection import train_test_split
import joblib
import numpy as np
import matplotlib.pyplot as plt

# Load data
X = joblib.load("X_features.pkl")
y = joblib.load("y_labels.pkl")
class_names = joblib.load("class_names.pkl")
rf = joblib.load("tea_disease_model.pkl")

# Split (same as your 90.52% run)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)

# Predict probabilities
y_score = rf.predict_proba(X_test)

# Binarize labels for multi-class ROC
n_classes = len(class_names)
y_bin = label_binarize(y_test, classes=range(n_classes))

# Plot ROC for each class
plt.figure(figsize=(8, 6))
for i in range(n_classes):
    fpr, tpr, _ = roc_curve(y_bin[:, i], y_score[:, i])
    roc_auc = auc(fpr, tpr)
    plt.plot(fpr, tpr, linewidth=2, label=f'{class_names[i]} (AUC = {roc_auc:.2f})')

plt.plot([0, 1], [0, 1], 'k--', linewidth=2)  # Diagonal
plt.xlim([0.0, 1.0])
plt.ylim([0.0, 1.05])
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('ROC Curves Per Class (Multi-Class, One-vs-Rest)')
plt.legend(loc="lower right")
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("fig6_roc.png", dpi=300, bbox_inches='tight')
plt.show()  # Shows preview
print("fig6_roc.png saved! Ready for paper.")