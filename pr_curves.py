from sklearn.metrics import precision_recall_curve, average_precision_score
from sklearn.preprocessing import label_binarize
from sklearn.model_selection import train_test_split
import joblib
import numpy as np
import matplotlib.pyplot as plt

# Load
X = joblib.load("X_features.pkl")
y = joblib.load("y_labels.pkl")
class_names = joblib.load("class_names.pkl")
rf = joblib.load("tea_disease_model.pkl")

# Split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
y_score = rf.predict_proba(X_test)

# Binarize
n_classes = len(class_names)
y_bin = label_binarize(y_test, classes=range(n_classes))

# Plot PR for each class
plt.figure(figsize=(8, 6))
for i in range(n_classes):
    precision, recall, _ = precision_recall_curve(y_bin[:, i], y_score[:, i])
    ap = average_precision_score(y_bin[:, i], y_score[:, i])
    plt.plot(recall, precision, linewidth=2, label=f'{class_names[i]} (AP = {ap:.2f})')

plt.xlabel('Recall')
plt.ylabel('Precision')
plt.title('Precision-Recall Curves Per Class')
plt.legend(loc="lower left")
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("fig8_pr_curves.png", dpi=300, bbox_inches='tight')
plt.show()
print("fig8_pr_curves.png saved!")